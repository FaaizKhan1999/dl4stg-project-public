"""Tensors for the learned models.

Inputs come only from splits.model_inputs() (Tasks A/B) and splits.forecast_batches() (Task C),
plus the training-period Features built from those inputs. Nothing here reads data/pilot/final.

Target: the normalised deviation r = (y - base) / s.
    Tasks A, C: base = historical average HA (approach x is_sunday x slot, training period),
                s = the approach's training median (both from features.py).
    Task B:     base = global-profile baseline (median normalised profile of the visible
                approaches x the road-class level), s = that road-class level. It is the same
                for every approach, so the held-out site's own statistics are never used.
Counts are recovered with base + s * r (NodeTensors.to_counts).

Layouts:
    NodeTensors.x        [T, N, C]  node-major, T = 60 days x 52 bins, channels = CHANNELS
    NodeTensors.grid()   [T, C_grid, H, W] via src.grid.build.Grid.to_tensor
    TaskCData.window()   [cases, W, N, C] (the forecast window ending at the origin)
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src import splits as S
from src.baselines.common import BINS_PER_DAY, Wide
from src.data.features import Features, _period

# ------------------------------------------------------------------ channels (one place)
# (channel, column of Features.table, scale). NaN -> 0 after scaling.
TIME_FEATURES = (
    ("slot_sin", "slot_sin", 1.0),
    ("slot_cos", "slot_cos", 1.0),
    ("is_sunday", "is_sunday", 1.0),
    ("min_to_sunset", "minutes_to_sunset", 1 / 720),
    ("min_since_sunrise", "minutes_since_sunrise", 1 / 720),
)
LIGHT_FEATURES = (  # per approach and bin, from the dataset's flags (allowed inputs)
    ("dark", "dark", 1.0),
    ("low_light", "low_light", 1.0),
)
CAMERA_FEATURES = (  # per approach and bin; NaN (-> 0) for held-out approaches in Task B
    ("positions_in_service", "positions_in_service", 1 / 6),
    ("camera_set_changed", "camera_set_changed", 1.0),
)
ROAD_CLASSES = ("primary", "primary_link", "secondary", "trunk")
NIGHT_CLASSES = ("night_blind", "night_ok", "night_partial", "unknown")
STATIC_FEATURES = (tuple(f"road_class_{x}" for x in ROAD_CLASSES)
                   + tuple(f"night_class_{x}" for x in NIGHT_CLASSES)
                   + ("lanes", "lanes_missing", "heading_sin", "heading_cos", "x_km", "y_km"))
CHANNELS = (("dev", "mask") + tuple(c for c, _, _ in TIME_FEATURES)
            + tuple(c for c, _, _ in LIGHT_FEATURES)
            + tuple(c for c, _, _ in CAMERA_FEATURES) + STATIC_FEATURES)
CH = {c: i for i, c in enumerate(CHANNELS)}
DEV, MASK = CH["dev"], CH["mask"]
TIME = [CH[c] for c, _, _ in TIME_FEATURES]
LIGHT = [CH[c] for c, _, _ in LIGHT_FEATURES]
CAMERA = [CH[c] for c, _, _ in CAMERA_FEATURES]
STATIC = [CH[c] for c in STATIC_FEATURES]
DEV_CLIP = 10.0  # input deviations are clipped to +-DEV_CLIP (targets are not)

# separate seed stream for synthetic training gaps (frozen masks use default_rng([seed, k]))
SYNTH_STREAM = 104_729


def training_rng(seed: int, epoch: int) -> np.random.Generator:
    return np.random.default_rng([SYNTH_STREAM, seed, epoch])


_CACHE: OrderedDict = OrderedDict()
CACHE_SIZE = 16


def cached(fn, *objs, **kw):
    """fn(*objs, **kw), memoised on the identity of `objs` (inputs, features, batches). The
    objects are kept referenced in the cache, so their ids cannot be reused while cached.
    Results are shared: callers must not modify them in place."""
    key = (fn.__module__, fn.__qualname__, tuple(id(o) for o in objs), tuple(sorted(kw.items())))
    if key in _CACHE:
        _CACHE.move_to_end(key)
        return _CACHE[key][1]
    val = fn(*objs, **kw)
    _CACHE[key] = (objs, val)
    while len(_CACHE) > CACHE_SIZE:
        _CACHE.popitem(last=False)
    return val


# ------------------------------------------------------------------ features (no counts)
def features_tensor(F: Features) -> tuple[np.ndarray, list[str], pd.DatetimeIndex]:
    """[T, N, C] with every feature channel filled and dev / mask = 0. Uses only Features.table
    (calendar, light, cameras, static metadata), so it carries no count."""
    tab = F.table
    nodes = list(tab.index.get_level_values(0).unique())   # index is sorted
    bins = pd.DatetimeIndex(tab.index.get_level_values(1)[: len(tab) // len(nodes)])
    N, T = len(nodes), len(bins)
    assert len(tab) == N * T and (tab.index.get_level_values(1)[T:2 * T] == bins).all()
    x = np.zeros((T, N, len(CHANNELS)), np.float32)
    for ch, col, sc in TIME_FEATURES + LIGHT_FEATURES + CAMERA_FEATURES:
        x[:, :, CH[ch]] = tab[col].to_numpy(float).reshape(N, T).T * sc
    st = tab.groupby(level=0).first().reindex(nodes)
    col = lambda c: st[c].to_numpy(float) if c in st else np.zeros(N)  # noqa: E731
    static = {f"road_class_{x}": col(f"road_class_{x}") for x in ROAD_CLASSES}
    static |= {f"night_class_{x}": col(f"night_class_{x}") for x in NIGHT_CLASSES}
    static["lanes"] = col("road_lanes_osm") / 4
    static["lanes_missing"] = col("road_lanes_missing")
    static["heading_sin"], static["heading_cos"] = col("heading_sin"), col("heading_cos")
    static["x_km"] = (col("lon") - 74.28) * 111.32 * np.cos(np.radians(31.5)) / 10
    static["y_km"] = (col("lat") - 31.5) * 110.57 / 10
    for c in STATIC_FEATURES:
        x[:, :, CH[c]] = static[c][None, :]
    return np.nan_to_num(x), nodes, bins


def wide_from_table(F: Features, column: str, nodes, bins) -> np.ndarray:
    """[T, N] of a Features.table column."""
    return F.table[column].to_numpy(float).reshape(len(nodes), len(bins)).T


# ------------------------------------------------------------------ node tensors (A, B)
@dataclass
class NodeTensors:
    x: np.ndarray            # [T, N, C] float32, channels = CHANNELS
    y: np.ndarray            # [T, N] target deviation; NaN where the count is not visible
    base: np.ndarray         # [T, N] counts the deviation is measured from
    scale: np.ndarray        # [N] s
    bins: pd.DatetimeIndex   # T
    nodes: list[str]         # N (sorted approach_id)
    target_base: str         # "ha" or "global"
    channels: tuple = field(default=CHANNELS)
    inputs: dict | None = field(default=None, repr=False)
    F: Features | None = field(default=None, repr=False)

    @property
    def shape(self):
        return self.x.shape

    def to_counts(self, r, t_idx=None, n_idx=None) -> np.ndarray:
        """base + s * r, for the whole [T, N] (indices None) or for (t_idx, n_idx) pairs."""
        if t_idx is None:
            return self.base + self.scale[None, :] * r
        return self.base[t_idx, n_idx] + self.scale[n_idx] * np.asarray(r, float)

    def index(self, rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        t = self.bins.get_indexer(pd.to_datetime(rows["bin"]))
        n = pd.Index(self.nodes).get_indexer(rows["approach_id"])
        if (t < 0).any() or (n < 0).any():
            raise ValueError("row outside the tensors")
        return t, n

    def period_mask(self, period) -> np.ndarray:
        lo, hi = _period(period)
        return np.asarray((self.bins >= lo) & (self.bins < hi))

    def days(self, a: np.ndarray) -> np.ndarray:
        """[T, ...] -> [D, 52, ...]."""
        return a.reshape(len(self.bins) // BINS_PER_DAY, BINS_PER_DAY, *a.shape[1:])

    def grid(self, grid) -> tuple[np.ndarray, list[str]]:
        """Grid view [T, C_grid, H, W]: deviation and mask per heading channel (N, E, S, W; summed
        / all-observed when approaches share a cell, as in Grid.to_tensor) plus the time-only
        features as constant planes."""
        from src.grid.build import CHANNELS as HEAD
        dev = np.where(self.x[..., MASK] > 0, self.x[..., DEV], np.nan)
        X, M = grid.to_tensor(pd.DataFrame(dev.T, index=self.nodes))
        planes = np.broadcast_to(self.x[:, 0, TIME][:, :, None, None],  # same for every approach
                                 (len(self.bins), len(TIME), grid.H, grid.W))
        G = np.concatenate([np.nan_to_num(X), M.astype(np.float32), planes], axis=1)
        names = ([f"dev_{h}" for h in HEAD] + [f"mask_{h}" for h in HEAD]
                 + [c for c, _, _ in TIME_FEATURES])
        return G.astype(np.float32), names


def global_base(inputs: dict, F: Features, nodes, bins, exclude=()) -> tuple[np.ndarray, np.ndarray]:
    """Task B base: the global-profile baseline (median normalised profile of the visible
    approaches, is_sunday x slot) x road-class level of the visible approaches. Returns
    (base [T, N], level [N]); nothing of a held-out approach's own counts enters.

    exclude: approaches treated as held out as well (a pseudo-new site in training): their
    medians and profiles are left out of the level and the profile, exactly as GlobalProfile
    leaves out a real held-out site."""
    from src.baselines.new_sites import GlobalProfile
    gp = GlobalProfile().fit(inputs, F, F.train_period)
    if len(exclude):
        med = F.median.drop(index=list(exclude), errors="ignore")
        vis = med[(med > 0) & med.notna()]
        gp.class_scale = vis.groupby(gp.road_class.reindex(vis.index)).median()
        gp.all_scale = float(vis.median())
        gp.visible = list(vis.index)
    g = gp._global(pd.DataFrame({"bin": bins}))
    lvl = gp.borrowed_scale(nodes)
    return g[:, None] * lvl[None, :], lvl


def node_tensors(inputs: dict, F: Features, target_base: str = "ha") -> NodeTensors:
    """Node-major tensors for Tasks A and B from model_inputs() and its Features.

    x[..., dev] = (count - HA) / s with each approach's own HA and median (0 where not observed,
    not normalisable, or held out); x[..., mask] = 1 where that deviation exists.
    y, base, scale follow `target_base` ("ha": Tasks A/C; "global": Task B, see module doc)."""
    x, nodes, bins = features_tensor(F)
    W = Wide(inputs["counts"])
    assert W.ids == nodes and (W.bins == bins).all()
    X = W.X.T                                            # [T, N], NaN where not observed
    ha = wide_from_table(F, "ha", nodes, bins)
    s = F.scale(nodes)
    s = np.where(s > 0, s, np.nan)
    dev = (X - ha) / s[None, :]
    ok = np.isfinite(dev)
    x[..., DEV] = np.where(ok, np.clip(dev, -DEV_CLIP, DEV_CLIP), 0.0)
    x[..., MASK] = ok
    if target_base == "ha":
        base, scale, y = ha, s, np.where(ok, dev, np.nan)
    elif target_base == "global":
        base, scale = global_base(inputs, F, nodes, bins)
        y = (X - base) / scale[None, :]
    else:
        raise ValueError(target_base)
    return NodeTensors(x, y, base, scale, bins, nodes, target_base, CHANNELS, inputs, F)


def hide_nodes(x: np.ndarray, hide: np.ndarray) -> np.ndarray:
    """Copy of x [..., N, C] with the approaches in `hide` ([..., N] bool, broadcastable) made
    to look held out, exactly as model_inputs() does for Task B: no deviation, no mask, no
    camera information."""
    x = x.copy()
    keep = ~np.broadcast_to(hide, x.shape[:-1])
    for c in [DEV, MASK] + CAMERA:
        x[..., c] *= keep
    return x


# ------------------------------------------------------------------ training gaps (Task A)
def outage_lengths() -> np.ndarray:
    """Outage run lengths (bins) from gap_lengths.parquet: the same distribution as the frozen
    masks (lengths only, never counts)."""
    return S._outage_run_lengths()


def synthetic_blocks(n: int, lengths: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One hidden block per row, [n, 52] bool: length drawn from `lengths` (capped at a day),
    start uniform over the positions where it fits in the day."""
    L = np.clip(rng.choice(lengths, n), 1, BINS_PER_DAY)
    start = np.floor(rng.random(n) * (BINS_PER_DAY - L + 1)).astype(int)
    s = np.arange(BINS_PER_DAY)[None, :]
    return (s >= start[:, None]) & (s < (start + L)[:, None])


def frozen_mask_bins(nodes, bins) -> np.ndarray:
    """[T, N] bool: every bin of every frozen gap mask (val, val2, test; all seeds)."""
    out = np.zeros((len(bins), len(nodes)), bool)
    ni = pd.Index(nodes)
    for split in ("val", "val2", "test"):
        for seed in S.SEEDS:
            m = S.load_gap_masks(split, seed)
            t, n = bins.get_indexer(m["bin"]), ni.get_indexer(m["approach_id"])
            ok = (t >= 0) & (n >= 0)
            out[t[ok], n[ok]] = True
    return out


@dataclass
class TaskAData:
    nt: NodeTensors
    pairs: np.ndarray        # [P, 2] (day, node) training samples, whole days in the period
    target_ok: np.ndarray    # [T, N] may be a training target: visible, not in any frozen mask

    def sample_bins(self) -> pd.DatetimeIndex:
        """Every bin any training sample reads (input context and targets)."""
        d = np.unique(self.pairs[:, 0])
        return self.nt.bins[(d[:, None] * BINS_PER_DAY + np.arange(BINS_PER_DAY)).ravel()]


def task_a_data(nt: NodeTensors, period) -> TaskAData:
    """Training samples for Task A: one (day, approach) per row, days inside `period`.
    Targets are hidden synthetic blocks (synthetic_blocks, per epoch); a bin of a frozen
    validation or test mask is never a target, even when it lies in the training period (val2)."""
    in_p = nt.days(nt.period_mask(period)).all(1)                 # whole days in the period
    target_ok = np.isfinite(nt.y) & ~frozen_mask_bins(nt.nodes, nt.bins)
    has = nt.days(target_ok).any(1) & in_p[:, None]               # [D, N]
    has &= np.isfinite(nt.scale)[None, :]
    return TaskAData(nt, np.argwhere(has), target_ok)


# ------------------------------------------------------------------ Task A on the grid (U-Net)
# One sample = one DAY on the cropped 500 m grid (src.grid.build, Grid.crop; 26 x 18 cells in the
# pilot), with the day's 52 bins folded into channels. Every input of the grid models of Task A
# is defined here only. Slot k of a cell = its approach with heading channel k (N, E, S, W; one
# approach per (cell, heading) in the pilot); slot planes are 0 where the cell has no approach
# in that direction (approach_present = 0).
A_SLOT_BIN = ("dev", "mask", "low_light")          # per slot and bin: deviation (0 where hidden /
#                                                    unobserved), observed-and-visible, low light
#                                                    (a per-approach flag, so per slot)
A_SLOT_STATIC = (("heading_sin", "heading_cos") + tuple(f"road_class_{x}" for x in ROAD_CLASSES)
                 + ("lanes", "lanes_missing") + tuple(f"night_class_{x}" for x in NIGHT_CLASSES)
                 + ("approach_present",))
A_SLOT_DAY = ("positions_in_service",)             # per slot: the day's mean (cameras in service)
A_BIN = ("dark", "min_to_sunset", "slot_sin", "slot_cos")   # per bin, the same in every cell
A_DAY = ("dow_sin", "dow_cos", "is_sunday")        # per day, the same in every cell


def a_grid_channels(n_bins: int = BINS_PER_DAY, n_slots: int | None = None) -> list[str]:
    """Names of the day_grid_inputs channels, in order."""
    n_slots = n_slots or N_HEAD_DIRS
    out = [f"{c}[{k}]@{b}" for c in A_SLOT_BIN for k in range(n_slots) for b in range(n_bins)]
    out += [f"{c}[{k}]" for c in A_SLOT_STATIC + A_SLOT_DAY for k in range(n_slots)]
    out += [f"{c}@{b}" for c in A_BIN for b in range(n_bins)]
    return out + list(A_DAY)


def day_grid_inputs(nt: NodeTensors, days: np.ndarray, grid, hide: np.ndarray | None = None) -> np.ndarray:
    """[len(days), C, H, W] float32 inputs of whole days on `grid` (channels: a_grid_channels).

    hide [len(days), N, 52] bool: bins made invisible on top of what model_inputs already hides
    (training: synthetic blocks and whole approaches); their deviation and mask are 0, exactly like
    the frozen mask bins at prediction time. Only feature channels and visible deviations are read,
    so a hidden bin's count never enters."""
    days = np.asarray(days)
    X = nt.days(nt.x)[days]                                   # [b, 52, N, C]
    b, T, N = X.shape[:3]
    r, c, k = grid_positions(grid, nt.nodes)
    S_ = N_HEAD_DIRS
    vis = X[..., MASK] > 0
    if hide is not None:
        vis = vis & ~np.asarray(hide, bool).transpose(0, 2, 1)
    dev = np.where(vis, X[..., DEV], 0.0)
    per_bin = np.stack([dev, vis.astype(np.float32), X[..., CH["low_light"]]], 1)   # [b, 3, 52, N]
    sb = np.zeros((b, len(A_SLOT_BIN), S_, T, grid.H, grid.W), np.float32)
    sb[:, :, k, :, r, c] = np.moveaxis(per_bin, -1, 0)       # advanced indices apart: [N, b, 3, 52]
    first = X[:, 0]                                                                  # [b, N, C]
    stat = [first[..., CH[ch]] for ch in A_SLOT_STATIC[:-1]] + [np.ones((b, N), np.float32)]
    stat.append(X[..., CH["positions_in_service"]].mean(1))
    st = np.stack(stat, 1)                                                           # [b, F, N]
    ss = np.zeros((b, st.shape[1], S_, grid.H, grid.W), np.float32)
    ss[:, :, k, r, c] = st                                    # adjacent advanced indices: [b, F, N]
    cal = np.stack([X[:, :, 0, CH[ch]] for ch in A_BIN], 1)                         # [b, 4, 52]
    dow = nt.bins[days * BINS_PER_DAY].day_of_week.to_numpy() * 2 * np.pi / 7
    day = np.stack([np.sin(dow), np.cos(dow), first[:, 0, CH["is_sunday"]]], 1)       # [b, 3]
    flat = np.concatenate([sb.reshape(b, -1, grid.H, grid.W), ss.reshape(b, -1, grid.H, grid.W),
                           np.broadcast_to(cal.reshape(b, -1)[..., None, None], (b, cal.shape[1] * T, grid.H, grid.W)),
                           np.broadcast_to(day[..., None, None], (b, 3, grid.H, grid.W))], axis=1)
    return np.ascontiguousarray(flat, np.float32)


def grid_to_nodes(out, grid, nodes, n_bins: int = BINS_PER_DAY):
    """Model output [b, 4 * n_bins, H, W] (slot-major) -> [b, N, n_bins] at each approach's
    (heading, row, col). Works on numpy arrays and torch tensors."""
    r, c, k = grid_positions(grid, nodes)
    o = out.reshape(out.shape[0], N_HEAD_DIRS, n_bins, grid.H, grid.W)
    if hasattr(o, "permute"):                                 # torch
        import torch
        r, c, k = (torch.from_numpy(a) for a in (r, c, k))
        return o[:, k, :, r, c].permute(1, 0, 2)
    return o[:, k, :, r, c].transpose(1, 0, 2)                # [N, b, n_bins] -> [b, N, n_bins]


def nodes_to_grid(v: np.ndarray, grid, nodes) -> np.ndarray:
    """Inverse of grid_to_nodes: [b, N, n_bins] -> [b, 4 * n_bins, H, W] (0 in empty slots)."""
    r, c, k = grid_positions(grid, nodes)
    b, N, T = v.shape
    o = np.zeros((b, N_HEAD_DIRS, T, grid.H, grid.W), v.dtype)
    o[:, k, :, r, c] = v.transpose(1, 0, 2)
    return o.reshape(b, -1, grid.H, grid.W)


# ------------------------------------------------------------------ baseline fills (Task A)
# The hybrid baseline (src.baselines.gap_filling.HybridInterpLowRank) and linear interpolation,
# recomputed on arrays for ANY set of visible bins (the frozen masks at prediction time, the
# synthetic blocks in training), as normalised deviations. They read only the visible bins of
# the same approach and day (and the low-rank bin basis fitted on the training period), exactly
# as the baselines do at test time.
HYBRID_LONG_MIN = 75


def hybrid_setup(inputs: dict, F: Features, train_period) -> dict:
    """The hybrid baseline's validation-selected setting (rank, ridge; from
    results/tables/baselines_runtime_and_hyperparameters.json) and its low-rank bin basis V
    [rank, 52], fitted on `train_period` exactly as the baseline (LowRank.fit)."""
    import json
    from src.baselines.gap_filling import LowRank
    from src.data.load import REPO_ROOT
    hp = json.loads((REPO_ROOT / "results/tables/baselines_runtime_and_hyperparameters.json")
                    .read_text())["A:hybrid_interp_lowrank"]["hyperparameters"]
    lr = LowRank(rank=int(hp["rank"]), ridge=float(hp["ridge"])).fit(inputs, F, train_period)
    return {"rank": int(hp["rank"]), "ridge": float(hp["ridge"]), "long_min": HYBRID_LONG_MIN,
            "V": lr.V.tolist()}


def day_fills(nt: NodeTensors, days, hyb: dict, hide: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(interp, hybrid) [len(days), N, 52] float32: linear interpolation's and the hybrid's fill
    of every bin of these whole days, as normalised deviations, from the VISIBLE bins only
    (observed in the inputs and not in `hide` [len(days), N, 52]). At a visible bin both equal its
    deviation. Interpolation is linear in counts between the nearest visible bins of the same
    approach and day (HA, i.e. deviation 0, before the first / after the last); the hybrid uses
    it inside invisible runs shorter than long_min and the low-rank fill (ridge projection of the
    day's visible deviations on V, count floored at 0) in longer ones."""
    days = np.asarray(days)
    y = nt.days(nt.y)[days].transpose(0, 2, 1)                     # [b, N, 52] dev, NaN = unseen
    ha = nt.days(nt.base)[days].transpose(0, 2, 1)
    s = nt.scale[None, :, None]
    vis = np.isfinite(y)
    if hide is not None:
        vis &= ~np.asarray(hide, bool)
    B = BINS_PER_DAY
    pos = np.broadcast_to(np.arange(B), y.shape)
    prev = np.maximum.accumulate(np.where(vis, pos, -1), axis=2)
    nxt = np.minimum.accumulate(np.where(vis, pos, B)[..., ::-1], axis=2)[..., ::-1]
    cnt = np.where(vis, ha + s * np.where(vis, y, 0.0), np.nan)       # visible counts
    ok = (prev >= 0) & (nxt < B)
    pc, nc = (np.take_along_axis(cnt, np.clip(i, 0, B - 1), 2) for i in (prev, nxt))
    w = (pos - prev) / np.maximum(nxt - prev, 1)
    interp_c = np.where(ok, pc + w * (nc - pc), ha)
    with np.errstate(invalid="ignore", divide="ignore"):
        interp = (interp_c - ha) / s
    # low-rank: u = (V_o V_o' + ridge I)^-1 V_o r_o per (day, approach)
    V = np.asarray(hyb["V"], float)                                   # [k, 52]
    r = np.where(vis, y, 0.0)
    A = np.einsum("kt,bnt,jt->bnkj", V, vis.astype(float), V) + hyb["ridge"] * np.eye(len(V))
    u = np.linalg.solve(A, np.einsum("kt,bnt->bnk", V, r)[..., None])[..., 0]
    corr = np.where(vis.any(2, keepdims=True), u @ V, 0.0)
    lr_c = np.maximum(ha + s * corr, 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        lowrank = (lr_c - ha) / s
    # length of the invisible run around each bin (as visible_gap_minutes)
    start = prev + 1
    end = nxt
    long_ = (end - start) * 15 >= hyb["long_min"]
    hybrid = np.where(vis, y, np.where(long_, lowrank, interp))
    interp = np.where(vis, y, interp)
    return (np.nan_to_num(interp).astype(np.float32), np.nan_to_num(hybrid).astype(np.float32))


# ------------------------------------------------------------------ Task B
@dataclass
class TaskBData:
    nt: NodeTensors
    pairs: np.ndarray        # [P, 2] (t, node): bins in the period where a visible approach
    site: np.ndarray         # [N] site index per node (pseudo-new sites hide all of a site)
    visible_sites: np.ndarray  # site indices with at least one visible approach
    y: np.ndarray            # [T, N] pseudo-new-site target: deviation from the Task B base
    base: np.ndarray         # [T, N]   computed WITHOUT the approach's own site (see task_b_data)
    scale: np.ndarray        # [N]

    def sample_bins(self) -> pd.DatetimeIndex:
        return self.nt.bins[np.unique(self.pairs[:, 0])]


def site_index(approaches: pd.DataFrame, nodes) -> np.ndarray:
    s = approaches.set_index("approach_id")["site_id"].astype(int).reindex(nodes).to_numpy()
    return np.unique(s, return_inverse=True)[1]


def task_b_data(nt: NodeTensors, period, approaches: pd.DataFrame) -> TaskBData:
    """Training samples for Task B: (bin, approach) where the approach is visible and observed.
    In training the approach's whole site is hidden (pseudo-new site, hide_nodes); the real
    held-out site has no visible bin, so it never appears as a sample or an input.

    The target's base (global profile x road-class level) is computed without the approach's
    own site, the same way as for the real held-out site, so its own level never enters."""
    assert nt.target_base == "global"
    in_p = nt.period_mask(period)
    vis = nt.x[..., MASK].astype(bool)
    site = site_index(approaches, nt.nodes)
    X = nt.to_counts(nt.y)                               # visible counts (NaN elsewhere)
    base = np.full_like(nt.base, np.nan)
    scale = np.full(len(nt.nodes), np.nan)
    for s in np.unique(site):
        cols = np.flatnonzero(site == s)
        b, lvl = global_base(nt.inputs, nt.F, nt.nodes, nt.bins, exclude=[nt.nodes[i] for i in cols])
        base[:, cols], scale[cols] = b[:, cols], lvl[cols]
    y = (X - base) / scale[None, :]
    ok = in_p[:, None] & vis & np.isfinite(y)
    return TaskBData(nt, np.argwhere(ok), site, np.unique(site[vis.any(0)]), y, base, scale)


# ------------------------------------------------------------------ Task C
# Inputs of EVERY Task C model, defined here only (pooled models take the case's own approach,
# graph models every approach at the origin):
C_SEQ = ("dev", "mask", "dark", "low_light", "slot_sin", "slot_cos", "is_sunday",
         "min_to_sunset", "min_since_sunrise")                    # per window bin
C_TARGET = ("dark", "low_light", "slot_sin", "slot_cos", "is_sunday", "min_to_sunset",
            "min_since_sunrise")                                  # per target bin (known ahead)
C_TARGET_EXTRA = ("same_day", "lag1d_dev", "lag7d_dev", "lag1d_obs", "lag7d_obs")
C_STATIC = tuple(c for c in STATIC_FEATURES if c not in ("x_km", "y_km"))
C_CONTEXT = ("day_mean_dev", "day_n_obs", "day_no_obs")           # 06:00 .. origin
N_TARGET = len(C_TARGET) + len(C_TARGET_EXTRA)
# The same inputs on the cropped 500 m grid (ConvLSTM), per cell and heading channel N/E/S/W
# (src.grid.build; one approach per (cell, heading) in the pilot). A per-direction channel is 0
# where the cell has no approach in that direction, flagged by no_approach. Cell-wide channels
# are the same for every approach (calendar, sun, dark) and are broadcast to every cell.
G_SEQ_DIR = ("dev", "mask", "low_light")                          # per window bin
G_SEQ_CELL = ("dark", "slot_sin", "slot_cos", "is_sunday", "min_to_sunset", "min_since_sunrise")
G_STATIC_DIR = C_CONTEXT + ("no_approach",)                       # at the origin
G_STATIC_CELL = ("occupied",)
G_TARGET_DIR = ("low_light", "lag1d_dev", "lag7d_dev", "lag1d_obs", "lag7d_obs")  # per horizon
G_TARGET_CELL = ("dark", "slot_sin", "slot_cos", "is_sunday", "min_to_sunset", "min_since_sunrise",
                 "same_day")                                      # per horizon
N_HEAD_DIRS = 4
# ConvLSTM v2: the 4 heading slots are a batch dimension with ONE set of weights; every slot gets
# the planes of its own approach (0 + no_approach where none), its nominal heading, and the
# cell-wide planes. Road features as in the pooled models (C_STATIC without the heading).
G2_ROAD = tuple(c for c in C_STATIC if not c.startswith("heading_"))
G2_SEQ_OWN = G_SEQ_DIR                                            # per window bin
G2_SEQ_CELL = G_SEQ_CELL
G2_STATIC_OWN = C_CONTEXT + ("no_approach",) + G2_ROAD            # at the origin
G2_STATIC_SLOT = ("slot_heading_sin", "slot_heading_cos")         # N 0, E 90, S 180, W 270 deg
G2_STATIC_CELL = ("occupied",)
G2_TARGET_OWN = G_TARGET_DIR                                      # per horizon
G2_TARGET_CELL = G_TARGET_CELL                                    # per horizon


@dataclass
class TaskCData:
    """Forecast cases, one per (approach, origin), built from a splits.ForecastBatch only.

    Per case (n):
      node, t_window [n, W]; dev, mask [n, W, N] every approach's window (<= origin)
      lag, lag_obs [n, H, 2]  deviation of each target bin 1 and 7 days earlier, and its mask
      y [n, H] target deviation (NaN: no target); base [n, H] HA at the target; scale [n]
      row_case, row_h  map each batch row to (case, horizon index)
    Per distinct origin bin (B), every approach:
      ob [n] origin-bin index of each case; ob_case [B] one case at that origin
      ob_lag [B, N, H, 4] (lag1d_dev, lag7d_dev, lag1d_obs, lag7d_obs)
      ob_ctx [B, N, 3]    same-day context (C_CONTEXT)
      ob_y [B, N, H]      targets (only approaches with a case at that origin)
    """
    cases: pd.DataFrame
    node: np.ndarray
    t_window: np.ndarray     # [n, W] index into feat's time axis
    dev: np.ndarray
    mask: np.ndarray
    lag: np.ndarray
    lag_obs: np.ndarray
    y: np.ndarray
    base: np.ndarray
    scale: np.ndarray
    row_case: np.ndarray
    row_h: np.ndarray
    feat: np.ndarray         # [T, N, C] count-free features (features_tensor)
    bins: pd.DatetimeIndex   # time axis of feat
    t_target: np.ndarray     # [n, H] index of each horizon's target bin (-1: no row)
    horizons: tuple
    ob: np.ndarray
    ob_case: np.ndarray
    ob_lag: np.ndarray
    ob_ctx: np.ndarray
    ob_y: np.ndarray
    nodes: list
    ob_base: np.ndarray = None   # [B, N, H] HA at each target (NaN: no target)
    node_scale: np.ndarray = None  # [N] s per approach

    def case_norm(self, idx) -> tuple[np.ndarray, np.ndarray]:
        """(scale, base) [n, H] of the cases' targets, float32, NaN -> 0 (for loss: wape)."""
        idx = np.asarray(idx)
        base = self.base[idx]
        s = np.broadcast_to(self.scale[idx][:, None], base.shape)
        return (np.nan_to_num(s).astype(np.float32), np.nan_to_num(base).astype(np.float32))

    def origin_norm(self, oidx) -> tuple[np.ndarray, np.ndarray]:
        """(scale, base) [b, N, H] of every approach's targets at origin bins oidx."""
        base = self.ob_base[np.asarray(oidx)]
        s = np.broadcast_to(self.node_scale[None, :, None], base.shape)
        return (np.nan_to_num(s).astype(np.float32), np.nan_to_num(base).astype(np.float32))

    def __len__(self):
        return len(self.cases)

    @property
    def n_origins(self) -> int:
        return len(self.ob_case)

    @property
    def t_origin(self) -> np.ndarray:
        return self.t_window[:, -1]

    def window(self, idx=None) -> np.ndarray:
        """[n, W, N, C]: features at the window bins with dev / mask filled in."""
        idx = np.arange(len(self)) if idx is None else np.asarray(idx)
        w = self.feat[self.t_window[idx]].copy()
        w[..., DEV] = self.dev[idx]
        w[..., MASK] = self.mask[idx]
        return w

    def own_window(self, idx, channels=C_SEQ) -> np.ndarray:
        """[n, W, k]: the case's own approach over the window (no other approach)."""
        idx = np.asarray(idx)
        n, k = self.node[idx], np.arange(len(idx))
        w = self.feat[self.t_window[idx], n[:, None]]          # [n, W, C] (a copy)
        w[..., DEV] = self.dev[idx][k, :, n]
        w[..., MASK] = self.mask[idx][k, :, n]
        return w[..., [CH[c] for c in channels]]

    def _target_feat(self, t_origin, nodes) -> np.ndarray:
        """[..., H, len(C_TARGET) + 1] calendar / light of each target bin + same-day flag."""
        to = t_origin[..., None]
        h = np.asarray(self.horizons)
        ok = (to % BINS_PER_DAY) + h < BINS_PER_DAY
        t = np.where(ok, to + h, to)
        f = self.feat[t, nodes[..., None]][..., [CH[c] for c in C_TARGET]] * ok[..., None]
        return np.concatenate([f, ok[..., None].astype(np.float32)], axis=-1)

    def case_inputs(self, idx) -> tuple:
        """Pooled models, the case's own approach only:
        seq [n, W, len(C_SEQ)], static [n, len(C_STATIC) + len(C_CONTEXT)],
        target [n, H, N_TARGET] (target-bin features, same-day flag, lags)."""
        idx = np.asarray(idx)
        n, ob = self.node[idx], self.ob[idx]
        static = self.feat[self.t_origin[idx], n][:, [CH[c] for c in C_STATIC]]
        static = np.concatenate([static, self.ob_ctx[ob, n]], axis=1)
        target = np.concatenate([self._target_feat(self.t_origin[idx], n), self.ob_lag[ob, n]], axis=-1)
        return (self.own_window(idx).astype(np.float32), static.astype(np.float32),
                target.astype(np.float32))

    def origin_inputs(self, oidx) -> tuple:
        """Graph models, every approach at once for origin bins `oidx`:
        seq [b, W, N, len(C_SEQ)], static [b, N, len(C_STATIC) + len(C_CONTEXT)],
        target [b, N, H, N_TARGET]."""
        oidx = np.asarray(oidx)
        c = self.ob_case[oidx]
        N = len(self.nodes)
        seq = self.window(c)[..., [CH[x] for x in C_SEQ]]
        to = self.t_origin[c]
        allN = np.broadcast_to(np.arange(N), (len(oidx), N))
        static = self.feat[to][:, :, [CH[x] for x in C_STATIC]]
        static = np.concatenate([static, self.ob_ctx[oidx]], axis=-1)
        target = np.concatenate([self._target_feat(np.repeat(to[:, None], N, 1), allN),
                                 self.ob_lag[oidx]], axis=-1)
        return seq.astype(np.float32), static.astype(np.float32), target.astype(np.float32)

    def grid_inputs(self, oidx, grid) -> tuple:
        """Grid models, origin_inputs scattered onto `grid` (a cropped src.grid.build.Grid):
        seq [b, W, 4 * len(G_SEQ_DIR) + len(G_SEQ_CELL) + 4 + 1, Hg, Wg] window channels plus the
        no_approach / occupied planes; static [b, 4 * len(G_STATIC_DIR) + 1, Hg, Wg];
        target [b, H * (4 * len(G_TARGET_DIR) + len(G_TARGET_CELL)), Hg, Wg].
        Direction-major within a feature: channel f * 4 + heading."""
        seq, static, target = self.origin_inputs(oidx)
        b, W, N, _ = seq.shape
        H = target.shape[2]
        r, c, k = grid_positions(grid, self.nodes)
        D = N_HEAD_DIRS

        def per_dir(x, names, cols):          # x [b, (W|H,) N, k] -> [b, (W|H,) len*4, Hg, Wg]
            lead = x.shape[1:-2]
            out = np.zeros((b, *lead, len(names), D, grid.H, grid.W), np.float32)
            v = x[..., [cols.index(n) for n in names]]           # [b, *lead, N, f]
            idx = (slice(None),) * (1 + len(lead))
            out[idx + (slice(None), k, r, c)] = np.moveaxis(v, -2, -1)
            return out.reshape(b, *lead, len(names) * D, grid.H, grid.W)

        def cell(x, names, cols):              # same for every approach: node 0
            v = x[..., 0, [cols.index(n) for n in names]]       # [b, *lead, f]
            return np.broadcast_to(v[..., None, None], (*v.shape, grid.H, grid.W))

        no_app = np.ones((D, grid.H, grid.W), np.float32)
        no_app[k, r, c] = 0
        occ = (no_app.min(0) == 0).astype(np.float32)[None]
        presence = np.concatenate([no_app, occ])                # [5, Hg, Wg]
        g_seq = np.concatenate([per_dir(seq, G_SEQ_DIR, C_SEQ), cell(seq, G_SEQ_CELL, C_SEQ),
                                np.broadcast_to(presence, (b, W, *presence.shape))], axis=2)
        st_cols = C_STATIC + C_CONTEXT
        ctx = per_dir(static, C_CONTEXT, st_cols)
        g_static = np.concatenate([ctx[:, :len(C_CONTEXT) * D], np.broadcast_to(presence, (b, *presence.shape))],
                                  axis=1)
        t_cols = C_TARGET + C_TARGET_EXTRA
        target = target.transpose(0, 2, 1, 3)                 # [b, H, N, t]
        g_target = np.concatenate([per_dir(target, G_TARGET_DIR, t_cols), cell(target, G_TARGET_CELL, t_cols)],
                                  axis=2).reshape(b, -1, grid.H, grid.W)
        return (np.ascontiguousarray(g_seq, np.float32), np.ascontiguousarray(g_static, np.float32),
                np.ascontiguousarray(g_target, np.float32))

    def slot_inputs(self, oidx, grid) -> tuple:
        """ConvLSTM v2: origin_inputs on `grid` with the heading slot as a batch dimension:
        seq [b, 4, W, len(G2_SEQ_OWN) + len(G2_SEQ_CELL), Hg, Wg];
        static [b, 4, len(G2_STATIC_OWN) + len(G2_STATIC_SLOT) + len(G2_STATIC_CELL), Hg, Wg];
        target [b, 4, H * (len(G2_TARGET_OWN) + len(G2_TARGET_CELL)), Hg, Wg].
        Slot k at (row, col) holds the approach with grid position (row, col, k), if any."""
        seq, static, target = self.origin_inputs(oidx)
        b, W = seq.shape[:2]
        H = target.shape[2]
        r, c, k = grid_positions(grid, self.nodes)
        D = N_HEAD_DIRS
        target = target.transpose(0, 2, 1, 3)                 # [b, H, N, t]

        def own(x, names, cols):          # x [b, *lead, N, f] -> [b, 4, *lead, f, Hg, Wg]
            lead = x.shape[1:-2]
            out = np.zeros((b, D, *lead, len(names), grid.H, grid.W), np.float32)
            v = x[..., [cols.index(n) for n in names]]       # [b, *lead, N, f]
            out[:, k, ..., r, c] = np.moveaxis(v, -2, 0)        # advanced indices first: [N, b, *lead, f]
            return out

        def cell(x, names, cols):          # same for every approach: node 0 -> [b, 4, *lead, f, Hg, Wg]
            v = x[..., 0, [cols.index(n) for n in names]]
            v = np.broadcast_to(v[..., None, None], (*v.shape, grid.H, grid.W))
            return np.broadcast_to(v[:, None], (b, D, *v.shape[1:]))

        no_app = np.ones((D, grid.H, grid.W), np.float32)
        no_app[k, r, c] = 0
        occ = (no_app.min(0) == 0).astype(np.float32)
        ang = np.deg2rad(90.0 * np.arange(D))
        slot = np.stack([np.sin(ang), np.cos(ang)], 1)[:, :, None, None] * np.ones((1, 1, grid.H, grid.W))
        g_seq = np.concatenate([own(seq, G2_SEQ_OWN, C_SEQ), cell(seq, G2_SEQ_CELL, C_SEQ)], axis=3)
        st_cols = C_STATIC + C_CONTEXT
        g_static = np.concatenate([
            own(static, C_CONTEXT, st_cols),
            np.broadcast_to(no_app[None, :, None], (b, D, 1, grid.H, grid.W)),
            own(static, G2_ROAD, st_cols),
            np.broadcast_to(slot[None], (b, D, 2, grid.H, grid.W)),
            np.broadcast_to(occ[None, None, None], (b, D, 1, grid.H, grid.W))], axis=2)
        t_cols = C_TARGET + C_TARGET_EXTRA
        g_target = np.concatenate([own(target, G2_TARGET_OWN, t_cols), cell(target, G2_TARGET_CELL, t_cols)],
                                  axis=3).reshape(b, D, -1, grid.H, grid.W)
        return (np.ascontiguousarray(g_seq, np.float32), np.ascontiguousarray(g_static, np.float32),
                np.ascontiguousarray(g_target, np.float32))

    # kept for callers of the first version
    def static(self, idx, channels) -> np.ndarray:
        idx = np.asarray(idx)
        return self.feat[self.t_origin[idx], self.node[idx]][:, [CH[c] for c in channels]]

    def to_counts(self, r) -> np.ndarray:
        """[n, H] deviations -> counts."""
        return self.base + self.scale[:, None] * r

    def sample_bins(self) -> pd.DatetimeIndex:
        """Every bin the cases read: the day up to the origin (incl. the window), the lags of
        every horizon's target bin, and the targets."""
        to = np.unique(self.t_origin)
        day = (to - to % BINS_PER_DAY)[:, None] + np.arange(BINS_PER_DAY)[None, :]
        t = [day[day <= to[:, None]], self.t_target[self.t_target >= 0]]
        h = np.asarray(self.horizons)
        same = (to % BINS_PER_DAY)[:, None] + h < BINS_PER_DAY
        for back in (1, 7):
            lt = to[:, None] + h - back * BINS_PER_DAY
            t.append(lt[same & (lt >= 0)])
        return self.bins[np.unique(np.concatenate(t))]


def grid_positions(grid, nodes) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(row, col, heading channel) of each node on `grid`; every node must have its own
    (cell, heading)."""
    pos = np.array([grid.index[n] for n in nodes])
    if len({tuple(p) for p in pos}) != len(nodes):
        raise ValueError("two approaches share a (cell, heading) channel")
    return pos[:, 0], pos[:, 1], pos[:, 2]


def task_c_data(batch: S.ForecastBatch, F: Features, horizons=S.HORIZONS) -> TaskCData:
    feat, nodes, bins = features_tensor(F)
    assert list(batch.approach_ids) == nodes
    ha = wide_from_table(F, "ha", nodes, bins)
    s = F.scale(nodes)
    s = np.where(s > 0, s, np.nan)
    o = batch.origins.reset_index(drop=True)
    key = pd.MultiIndex.from_frame(o[["approach_id", "origin_bin"]])
    codes, uniq = pd.factorize(key)
    first = np.unique(codes, return_index=True)[1]
    cases = pd.DataFrame(list(uniq), columns=["approach_id", "origin_bin"])
    n, Wn, N, H = len(cases), batch.x_all.shape[2], len(nodes), len(horizons)
    node = pd.Index(nodes).get_indexer(cases["approach_id"])
    t_o = bins.get_indexer(pd.DatetimeIndex(cases["origin_bin"]))
    assert (t_o >= 0).all()
    tw = t_o[:, None] + np.arange(-Wn + 1, 1)[None, :]
    xa = batch.x_all[first].transpose(0, 2, 1)           # [n, W, N]
    ma = batch.m_all[first].transpose(0, 2, 1)
    dev = (xa - ha[tw]) / s[None, None, :]
    ok = ma & np.isfinite(dev)
    clip = lambda v: np.clip(v, -DEV_CLIP, DEV_CLIP)  # noqa: E731

    # per distinct origin bin: lags and same-day context of every approach
    ob = batch.ob_of[first]
    t_ob = bins.get_indexer(batch.ob_bins)
    assert (t_ob >= 0).all()
    B = len(t_ob)
    ob_case = np.full(B, -1)
    ob_case[ob[::-1]] = np.arange(n)[::-1]               # first case at each origin bin
    h = np.asarray(horizons)
    ob_lag = np.zeros((B, N, H, 4), np.float32)
    for j, back in enumerate((1, 7)):
        tl = t_ob[:, None] + h[None, :] - back * BINS_PER_DAY          # [B, H]
        hal = ha[np.maximum(tl, 0)].transpose(0, 2, 1)                 # [B, N, H]
        d = (batch.lag_x[..., j] - hal) / s[None, :, None]
        good = batch.lag_m[..., j] & np.isfinite(d) & (tl >= 0)[:, None, :]
        ob_lag[..., j] = np.where(good, clip(d), 0)
        ob_lag[..., 2 + j] = good
    day0 = t_ob - t_ob % BINS_PER_DAY
    had = ha[day0[:, None] + np.arange(BINS_PER_DAY)[None, :]].transpose(0, 2, 1)   # [B, N, 52]
    dd = (batch.day_x - had) / s[None, :, None]
    good = batch.day_m & np.isfinite(dd)
    cnt = good.sum(-1)
    mean = np.where(cnt > 0, np.where(good, clip(dd), 0).sum(-1) / np.maximum(cnt, 1), 0)
    ob_ctx = np.stack([mean, cnt / BINS_PER_DAY, (cnt == 0).astype(float)], -1).astype(np.float32)

    hi = {hz: i for i, hz in enumerate(horizons)}
    rh = o["horizon"].map(hi).to_numpy()
    t_t = bins.get_indexer(pd.DatetimeIndex(o["target_bin"]))
    sn = s[node[codes]]
    y = np.full((n, H), np.nan)
    tt = np.full((n, H), -1)
    tt[codes, rh] = t_t
    base = np.full((n, H), np.nan)
    base[codes, rh] = ha[t_t, node[codes]]
    if batch.y is not None:
        y[codes, rh] = (batch.y - base[codes, rh]) / sn
    ob_y = np.full((B, N, H), np.nan)
    ob_y[ob[codes], node[codes], rh] = y[codes, rh]
    ob_base = np.full((B, N, H), np.nan)
    ob_base[ob[codes], node[codes], rh] = base[codes, rh]
    lag = ob_lag[ob, node][..., :2]
    lag_obs = ob_lag[ob, node][..., 2:]
    return TaskCData(cases, node, tw, np.where(ok, clip(dev), 0).astype(np.float32),
                     ok.astype(np.float32), lag, lag_obs, y, base, s[node], codes, rh, feat, bins,
                     tt, tuple(horizons), ob, ob_case, ob_lag, ob_ctx, ob_y, list(nodes), ob_base, s)
