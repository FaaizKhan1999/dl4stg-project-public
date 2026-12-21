"""Tests of the learned-model framework (src/models/): leakage guards, round trips,
reproducibility and coverage, using the dummy MLP."""
import copy
import re

import numpy as np
import pandas as pd
import pytest

from src import evaluate as E
from src import splits as S
from src.data.features import build_features
from src.data.load import PILOT_DIR, REPO_ROOT, load_pilot
from src.models import data as D
from src.models import registry
from src.models.select import Runner, final_fit

pytestmark = pytest.mark.skipif(not (PILOT_DIR / "counts_15min.parquet").exists(),
                                reason="pilot data not available (private, not committed)")

QUICK = {"hidden": 8, "max_epochs": 1}
TASKS = ("A", "B", "C")


@pytest.fixture(scope="module")
def d():
    return load_pilot()


def _perturb(d, rows):
    """Copy of the data with the counts (and camera fields) of `rows` changed."""
    d2 = copy.copy(d)
    c = d["counts_15min"].copy()
    c.loc[rows, "count"] = c.loc[rows, "count"] * 3 + 77
    c.loc[rows, "positions_in_service"] = 5
    c.loc[rows, "camera_set"] = "changed"
    d2["counts_15min"] = c
    return d2


def _equal(a, b):
    np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


# ------------------------------------------------------------------ periods
@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("period", ["train", "train_tune"])
def test_training_tensors_stay_in_their_period(d, task, period):
    """Final fits read nothing from val1 or test; tuning fits nothing from val1, val2 or test
    (inputs and targets alike)."""
    R = Runner(d, task, seeds=[0])
    hi = S.periods()[period][1]
    for m in R.replicas(registry.get("mlp", task), QUICK, period):
        b = m.data.sample_bins()
        assert len(b) and b.max() < hi
        for p in ("test", "val") + (("val2",) if period == "train_tune" else ()):
            assert not S.in_period(pd.Series(b), p).any()


def test_task_a_frozen_mask_bins_are_never_targets(d):
    inp = S.model_inputs(d, "A", mask=S.load_gap_masks("test", 0))
    F = build_features(inp, "train")
    nt = D.node_tensors(inp, F)
    a = D.task_a_data(nt, "train")
    frozen = D.frozen_mask_bins(nt.nodes, nt.bins)
    in_train = nt.period_mask("train")
    assert (frozen[in_train] & np.isfinite(nt.y[in_train])).any()   # val2 masks lie in train
    assert not (a.target_ok & frozen).any()
    # the batches' target masks come from target_ok: check them directly too
    m = registry.get("mlp", "A")(seed=0, **QUICK).prepare(inp, F, "train")
    ok_sum = sum(int(b[2].sum()) for b in m.batches(0))
    P = a.pairs
    hide = D.synthetic_blocks(len(P), D.outage_lengths(), D.training_rng(0, 0))
    assert ok_sum == int((nt.days(a.target_ok)[P[:, 0], :, P[:, 1]] & hide).sum())


# ------------------------------------------------------------------ Task B
@pytest.mark.parametrize("fold", [2, 3])
def test_task_b_held_out_site_never_in_its_fold(d, fold):
    f = S.load_folds()[fold]
    held = d["counts_15min"]["approach_id"].isin(f.held_out)
    d2 = _perturb(d, held)
    cls = registry.get("mlp", "B")
    out = []
    for dd in (d, d2):
        inp = S.model_inputs(dd, "B", fold=fold)
        F = build_features(inp, "train")
        nt = D.node_tensors(inp, F, "global")
        b = D.task_b_data(nt, "train", inp["approaches"])
        m = cls(seed=0, **QUICK).fit(inp, F, "train", epochs=1)
        pred = m.predict(inp, F, E.prediction_rows(dd, "B", "test", fold=fold), fold=fold)
        out.append((nt, b, m.params(), pred))
    (nt, b, p0, pr0), (nt2, b2, p1, pr1) = out
    _equal(nt.x, nt2.x)
    _equal(nt.y, nt2.y)
    _equal(nt.base, nt2.base)
    _equal(b.pairs, b2.pairs)
    for k in p0:
        _equal(p0[k], p1[k])
    _equal(pr0["y_hat"], pr1["y_hat"])
    hi = [nt.nodes.index(a) for a in f.held_out]
    assert not nt.x[:, hi][..., [D.DEV, D.MASK] + D.CAMERA].any()
    assert np.isnan(nt.y[:, hi]).all()
    assert not np.isin(b.pairs[:, 1], hi).any()


# ------------------------------------------------------------------ Task C
def test_task_c_windows_same_day_and_nothing_after_origin(d):
    inp = S.model_inputs(d, "C")
    F = build_features(inp, "train")
    c = D.task_c_data(S.forecast_batches(d, "train", include_target=True), F)
    day = c.t_window // 52
    assert (day == day[:, :1]).all()                                  # window within one day
    has = c.t_target >= 0
    assert ((c.t_target // 52)[has] == np.broadcast_to(day[:, :1], c.t_target.shape)[has]).all()
    assert (c.t_window[:, -1:] < np.where(has, c.t_target, np.iinfo(int).max)).all()
    # the forecast_batches guard: counts after a cut-off change nothing for earlier origins
    cut = pd.Timestamp("2026-10-25 12:00", tz="Asia/Karachi")
    o = S.load_forecast_origins("test")
    o = o[o["origin_bin"] <= cut]
    d2 = copy.copy(d)
    cc = d["counts_15min"].copy()
    cc.loc[cc["bin"] > cut, "count"] = 9999.0
    d2["counts_15min"] = cc
    b0, b1 = (S.forecast_batches(x, "test", origins=o) for x in (d, d2))
    for k in ("day_x", "day_m", "lag_x", "lag_m"):              # the guard's new per-origin arrays
        _equal(getattr(b0, k), getattr(b1, k))
    c0, c1 = D.task_c_data(b0, F), D.task_c_data(b1, F)
    for k in ("dev", "mask", "lag", "lag_obs", "ob_lag", "ob_ctx"):
        _equal(getattr(c0, k), getattr(c1, k))
    for x0, x1 in zip(c0.case_inputs(np.arange(len(c0))), c1.case_inputs(np.arange(len(c1)))):
        _equal(x0, x1)
    for x0, x1 in zip(c0.origin_inputs(np.arange(c0.n_origins)), c1.origin_inputs(np.arange(c1.n_origins))):
        _equal(x0, x1)
    # bins after each origin are never filled; lags lie strictly before the origin
    slot = (b0.ob_bins.hour - 6) * 4 + b0.ob_bins.minute // 15
    after = np.arange(52)[None, :] > np.asarray(slot)[:, None]
    assert np.isnan(b0.day_x[after[:, None, :].repeat(b0.day_x.shape[1], 1)]).all()
    assert not b0.day_m[after[:, None, :].repeat(b0.day_m.shape[1], 1)].any()
    assert c0.bins[c0.t_origin].max() <= cut and (c0.ob_ctx[..., 1] > 0).any()
    m = registry.get("mlp", "C")(seed=0, **QUICK).fit(
        inp, F, "train", train_batch=S.forecast_batches(d, "train", include_target=True))
    _equal(m.predict(b0, F)["y_hat"], m.predict(b1, F)["y_hat"])


# ------------------------------------------------------------------ deviations
def test_deviation_round_trip(d):
    inp = S.model_inputs(d, "A", mask=S.load_gap_masks("test", 0))
    F = build_features(inp, "train")
    X = inp["counts"].pivot(index="bin", columns="approach_id", values="count").to_numpy()
    nt = D.node_tensors(inp, F, "ha")
    ok = nt.x[..., D.MASK] > 0
    np.testing.assert_allclose(nt.to_counts(nt.y)[ok], X[ok], rtol=1e-9, atol=1e-9)
    ntb = D.node_tensors(inp, F, "global")
    okb = np.isfinite(ntb.y)
    assert okb.sum() >= ok.sum()
    np.testing.assert_allclose(ntb.to_counts(ntb.y)[okb], X[okb], rtol=1e-9, atol=1e-9)
    b = S.forecast_batches(d, "train", include_target=True)
    c = D.task_c_data(b, build_features(S.model_inputs(d, "C"), "train"))
    yc = c.to_counts(c.y)[c.row_case, c.row_h]
    okc = np.isfinite(b.y) & np.isfinite(yc)
    assert okc.mean() > 0.99
    np.testing.assert_allclose(yc[okc], b.y[okc], rtol=1e-9, atol=1e-9)
    G, names = nt.grid(__import__("src.grid.build", fromlist=["build_grid"]).build_grid(d))
    assert G.shape[:2] == (len(nt.bins), len(names)) and np.isfinite(G).all()


# ------------------------------------------------------------------ reproducibility
def test_same_seed_same_predictions(d, tmp_path):
    inp = S.model_inputs(d, "A", mask=S.load_gap_masks("test", 0))
    F = build_features(inp, "train")
    rows = E.prediction_rows(d, "A", "test", seed=0)
    cls = registry.get("mlp", "A")
    m1 = cls(seed=0, hidden=8).fit(inp, F, "train", epochs=3)
    m2 = cls(seed=0, hidden=8).fit(inp, F, "train", epochs=3)
    p1, p2 = (m.predict(inp, F, rows, seed=0)["y_hat"].to_numpy() for m in (m1, m2))
    _equal(p1, p2)
    p3 = cls(seed=1, hidden=8).fit(inp, F, "train", epochs=3).predict(inp, F, rows, seed=0)
    assert not np.array_equal(p1, p3["y_hat"].to_numpy())
    m3 = cls.load(m1.save(tmp_path / "m.pt"))                        # save / load
    _equal(p1, m3.predict(inp, F, rows, seed=0)["y_hat"].to_numpy())


@pytest.mark.parametrize("task", TASKS)
def test_fit_uses_training_period_only(d, task):
    d2 = _perturb(d, ~S.in_period(d["counts_15min"]["bin"], "train"))
    cls = registry.get("mlp", task)
    params = []
    for dd in (d, d2):
        if task == "A":
            inp = S.model_inputs(dd, "A", mask=S.load_gap_masks("test", 0))
            kw = {}
        elif task == "B":
            inp = S.model_inputs(dd, "B", fold=2)
            kw = {}
        else:
            inp = S.model_inputs(dd, "C")
            kw = {"train_batch": S.forecast_batches(dd, "train", include_target=True)}
        F = build_features(inp, "train")
        params.append(cls(seed=0, **QUICK).fit(inp, F, "train", **kw).params())
    for k in params[0]:
        _equal(params[0][k], params[1][k])


# ------------------------------------------------------------------ coverage
@pytest.mark.parametrize("task", TASKS)
def test_mlp_covers_every_scored_bin(d, task):
    R = Runner(d, task)
    models, _ = final_fit(R, registry.get("mlp", task), QUICK, 1, log=None)
    pred = R.predict(models, "test")
    assert np.isfinite(pred["y_hat"]).all() and (pred["y_hat"] >= 0).all()
    req = E._required(d, task, "test")
    assert len(pred) == len(req[req["in_main"] | req["in_appendix"]].drop_duplicates(E._key(task)))
    with _no_missing():
        res = E.score(pred, d, task, "test")
    # the fast pooled error used for early stopping equals the scorer's numbers
    s = res["summary"]
    s = s[s["variant"] == "main"]
    if task == "A":
        g = s[s["group"].str.startswith("seed=")]
        ref = float((g["MAE"] * g["n"]).sum())
    elif task == "B":
        g = s[(s["group"] == "pooled") & (s["subset"] == "held_out_site")].iloc[0]
        ref = float(g["MAE_norm"] * g["n_norm"])
    else:
        g = s[s["group"] == "pooled"].iloc[0]
        ref = float(g["MAE"] * g["n"])
    assert R.pooled(pred, "test")[0] == pytest.approx(ref, rel=1e-9)


class _no_missing:
    """Fail on any scorer warning about missing appendix bins."""

    def __enter__(self):
        import warnings
        self._w = warnings.catch_warnings(record=True)
        self.rec = self._w.__enter__()
        warnings.simplefilter("always")

    def __exit__(self, *exc):
        self._w.__exit__(*exc)
        assert not [w for w in self.rec if "no prediction" in str(w.message)]


def test_model_code_uses_no_forbidden_column():
    forbidden = ["expected_count", "mean_count_observed", "observed_share", "eligible_target",
                 "suspect_low", "low_volume", "uncertain", "coverage_min", "lane_lost_min",
                 "approach_lost_min", "approach_silent_min", "missing_lanes", "core_lane_reads",
                 "all_lane_reads", "valid_vehicles", "invalid_reads", "evening_to_afternoon_ratio",
                 "counts_by_type"]
    for f in (REPO_ROOT / "src" / "models").glob("*.py"):
        text = f.read_text()
        assert not re.search(r"read_parquet|load_pilot|PILOT_DIR", text), f.name
        for col in forbidden:
            assert not re.search(rf"[\"']{col}[\"']", text), f"{f.name} mentions {col}"


def test_registry():
    assert "mlp" in registry.names()
    assert {registry.get("mlp", t).task for t in TASKS} == set(TASKS)
    with pytest.raises(KeyError):
        registry.get("nope", "A")


# ------------------------------------------------------------------ framework fixes
def test_channels_include_light_flags(d):
    assert {"dark", "low_light"} <= set(D.CHANNELS) and len(D.CHANNELS) == len(set(D.CHANNELS))
    inp = S.model_inputs(d, "A", mask=S.load_gap_masks("test", 0))
    F = build_features(inp, "train")
    nt = D.node_tensors(inp, F)
    assert nt.x.shape == (60 * 52, 22, 25) and len(D.CHANNELS) == 25
    for c in ("dark", "low_light"):
        _equal(nt.x[..., D.CH[c]], D.wide_from_table(F, c, nt.nodes, nt.bins))


@pytest.mark.parametrize("fold", [2, 5])
def test_task_b_pseudo_site_base_excludes_its_own_site(d, fold):
    """A pseudo-new site's target base (global profile x road-class level) equals the base it
    would get if it were really held out together with the fold's site."""
    f = S.load_folds()[fold]
    inp = S.model_inputs(d, "B", fold=fold)
    F = build_features(inp, "train")
    b = D.task_b_data(D.node_tensors(inp, F, "global"), "train", inp["approaches"])
    a = inp["approaches"].set_index("approach_id")["site_id"].astype(int)
    checked = 0
    for site in sorted({int(a[n]) for n in b.nt.nodes} - set(f.sites)):
        own = [n for n in b.nt.nodes if a[n] == site]
        cols = [b.nt.nodes.index(n) for n in own]
        if not np.isfinite(b.y[:, cols]).any():
            continue
        f2 = S.Fold(99, tuple(f.sites) + (site,), tuple(sorted(set(f.held_out) | set(own))), ())
        inp2 = S.model_inputs(d, "B", fold=f2)
        nt2 = D.node_tensors(inp2, build_features(inp2, "train"), "global")
        np.testing.assert_allclose(b.base[:, cols], nt2.base[:, cols], rtol=1e-12)
        np.testing.assert_allclose(b.scale[cols], nt2.scale[cols], rtol=1e-12)
        checked += 1
    assert checked >= 3
    assert not np.allclose(b.scale, b.nt.scale, equal_nan=True)   # the fix changes something


def test_git_commit_counts_untracked_code_as_dirty():
    probe = REPO_ROOT / "configs" / "_untracked_probe_test.yaml"
    try:
        probe.write_text("probe: 1\n")
        assert E.git_commit().endswith("-dirty")
    finally:
        probe.unlink(missing_ok=True)


# ------------------------------------------------------------------ pooled GRU / TCN (Task C)
SEQ_MODELS = ("gru", "tcn")
SEQ_HP = {"hidden": 8, "layers": 2, "dropout": 0.1, "emb_dim": 4}


@pytest.fixture(scope="module")
def c_ctx(d):
    inp = S.model_inputs(d, "C")
    return inp, build_features(inp, "train"), S.forecast_batches(d, "train", include_target=True)


@pytest.mark.parametrize("name", SEQ_MODELS)
def test_seq_model_tuning_reads_nothing_after_train_tune(d, name):
    R = Runner(d, "C", seeds=[0, 1])
    hi = S.periods()["train_tune"][1]
    for m in R.replicas(registry.get(name, "C"), {**SEQ_HP, "max_epochs": 1}, "train_tune"):
        b = m.data.sample_bins()
        assert b.max() < hi
        assert np.isfinite(m.data.y).any()
        for p in ("val", "val2", "test"):
            assert not S.in_period(pd.Series(b), p).any()


@pytest.mark.parametrize("name", SEQ_MODELS)
def test_seq_model_ignores_the_future(d, c_ctx, name):
    """The forecast_batches guard still holds: counts after a cut-off change no prediction for
    earlier origins (inputs and target-bin features are all at or before the origin / known)."""
    inp, F, tb = c_ctx
    m = registry.get(name, "C")(seed=0, **SEQ_HP).fit(inp, F, "train", epochs=1, train_batch=tb)
    cut = pd.Timestamp("2026-10-25 12:00", tz="Asia/Karachi")
    o = S.load_forecast_origins("test")
    o = o[o["origin_bin"] <= cut]
    d2 = copy.copy(d)
    cc = d["counts_15min"].copy()
    cc.loc[cc["bin"] > cut, "count"] = 9999.0
    d2["counts_15min"] = cc
    p0 = m.predict(S.forecast_batches(d, "test", origins=o), F)["y_hat"].to_numpy()
    p1 = m.predict(S.forecast_batches(d2, "test", origins=o), F)["y_hat"].to_numpy()
    _equal(p0, p1)


@pytest.mark.parametrize("name", SEQ_MODELS)
def test_seq_model_same_seed_same_predictions(d, c_ctx, name, tmp_path):
    inp, F, tb = c_ctx
    b = S.forecast_batches(d, "val", origins=S.load_forecast_origins("val"))
    cls = registry.get(name, "C")
    fit = lambda s: cls(seed=s, **SEQ_HP).fit(inp, F, "train", epochs=2, train_batch=tb)  # noqa: E731
    m1, m2 = fit(0), fit(0)
    p1 = m1.predict(b, F)["y_hat"].to_numpy()
    _equal(p1, m2.predict(b, F)["y_hat"].to_numpy())
    assert not np.array_equal(p1, fit(1).predict(b, F)["y_hat"].to_numpy())
    _equal(p1, cls.load(m1.save(tmp_path / "m.pt")).predict(b, F)["y_hat"].to_numpy())
    assert len(p1) == len(b.origins) and np.isfinite(p1).all()


def test_tcn_is_causal_and_covers_the_window():
    """The output at the origin depends on every bin of the 8-bin window, and the output at any
    bin never depends on later bins."""
    import torch
    from src.models.tcn import TCNEncoder
    torch.manual_seed(0)
    enc = TCNEncoder(3, 32, 1, 0.0).eval()
    x = torch.randn(1, 8, 3, requires_grad=True)
    enc(x).sum().backward()
    assert (x.grad.abs().sum(-1) > 0).all()          # receptive field covers the window
    x = torch.randn(1, 8, 3)
    y = x.clone()
    y[:, 5:] = 99.0                                   # change bins 5..7
    a, b = (enc.blocks(v.transpose(1, 2)) for v in (x, y))
    torch.testing.assert_close(a[:, :, :5], b[:, :, :5])


# ------------------------------------------------------------------ Graph WaveNet (Task C)
GWN = ("gwn_none", "gwn_movements", "gwn_full")
GWN_HP = {"channels": 8, "blocks": 1, "dropout": 0.1, "batch_size": 32}


@pytest.mark.parametrize("name", GWN)
def test_gwn_ignores_the_future(d, c_ctx, name):
    """The guard on the batched graph input: counts after a cut-off change neither the
    [origin, W, N, C] inputs nor any prediction for earlier origins."""
    inp, F, tb = c_ctx
    m = registry.get(name, "C")(seed=0, **GWN_HP).fit(inp, F, "train", epochs=1, train_batch=tb)
    cut = pd.Timestamp("2026-10-25 12:00", tz="Asia/Karachi")
    o = S.load_forecast_origins("test")
    o = o[o["origin_bin"] <= cut]
    d2 = copy.copy(d)
    cc = d["counts_15min"].copy()
    cc.loc[cc["bin"] > cut, "count"] = 9999.0
    d2["counts_15min"] = cc
    b0, b1 = (S.forecast_batches(x, "test", origins=o) for x in (d, d2))
    c0, c1 = D.task_c_data(b0, F), D.task_c_data(b1, F)
    for x0, x1 in zip(c0.origin_inputs(np.arange(c0.n_origins)), c1.origin_inputs(np.arange(c1.n_origins))):
        _equal(x0, x1)
    _equal(m.predict(b0, F)["y_hat"], m.predict(b1, F)["y_hat"])


def test_gwn_adjacency_from_training_data_only(d):
    """Movements outside the fit period change nothing: train_tune ignores val2 too."""
    from src.models.gwnet import transition_matrices
    tt = d["travel_times_15min"]
    for period in ("train", "train_tune"):
        out = []
        for shift in (False, True):
            d2 = copy.copy(d)
            if shift:
                t2 = tt.copy()
                later = ~S.in_period(t2["bin"], period)
                t2.loc[later, "vehicles"] = t2.loc[later, "vehicles"] * 7 + 3
                d2["travel_times_15min"] = t2
            inp = S.model_inputs(d2, "C")
            out.append(transition_matrices(inp, period, sorted(inp["approaches"]["approach_id"])))
        for a, b in zip(*out):
            _equal(a, b)
        assert (out[0][0] > 0).sum() > 20
        np.testing.assert_allclose(out[0][0].sum(1)[out[0][0].sum(1) > 0], 1.0)


@pytest.mark.parametrize("name", GWN)
def test_gwn_same_seed_same_predictions(d, c_ctx, name, tmp_path):
    inp, F, tb = c_ctx
    b = S.forecast_batches(d, "val", origins=S.load_forecast_origins("val"))
    cls = registry.get(name, "C")
    fit = lambda s: cls(seed=s, **GWN_HP).fit(inp, F, "train", epochs=2, train_batch=tb)  # noqa: E731
    m1, m2 = fit(0), fit(0)
    p1 = m1.predict(b, F)["y_hat"].to_numpy()
    _equal(p1, m2.predict(b, F)["y_hat"].to_numpy())
    assert not np.array_equal(p1, fit(1).predict(b, F)["y_hat"].to_numpy())
    _equal(p1, cls.load(m1.save(tmp_path / "m.pt")).predict(b, F)["y_hat"].to_numpy())


def test_gwn_variants_differ_only_in_the_graph(d, c_ctx):
    """gwn_movements vs gwn_full: same settings, same fixed supports; full adds only the adaptive
    adjacency (E1, E2 and its diffusion terms). With those terms zeroed and the shared weights
    copied, full computes exactly what movements computes. gwn_none has no support at all."""
    import torch
    inp, F, tb = c_ctx
    mk = lambda n: registry.get(n, "C")(seed=0, **GWN_HP).prepare(inp, F, "train", train_batch=tb)  # noqa: E731
    none, mov, full = mk("gwn_none"), mk("gwn_movements"), mk("gwn_full")
    assert mov.hp == full.hp == none.hp
    assert mov.dims["supports"] == full.dims["supports"] and len(mov.dims["supports"]) == 2
    assert none.dims["supports"] == []
    sm, sf = mov.net.state_dict(), full.net.state_dict()
    extra = set(sf) - set(sm)
    assert set(sm) <= set(sf)
    assert extra and all(k in ("E1", "E2") or ".terms.adp_" in k for k in extra)
    assert all(sm[k].shape == sf[k].shape for k in sm)
    assert not any(".terms.fwd_" in k or ".terms.bwd_" in k for k in none.net.state_dict())
    with torch.no_grad():
        full.net.load_state_dict({**sf, **sm})
        for k in extra:
            if ".terms.adp_" in k:
                full.net.state_dict()[k].zero_()
    x = [torch.from_numpy(a) for a in mov.data.origin_inputs(np.arange(16))]
    mov.net.eval(), full.net.eval()
    with torch.no_grad():
        torch.testing.assert_close(mov.net(*x), full.net(*x))


def test_gwn_loss_only_on_target_approaches(d, c_ctx):
    inp, F, tb = c_ctx
    m = registry.get("gwn_movements", "C")(seed=0, **GWN_HP).prepare(inp, F, "train", train_batch=tb)
    targets = set(S.load_targets())
    allowed = np.array([n in targets for n in m.data.nodes])
    for *_, mask in m.batches(0):
        assert not mask.numpy()[:, ~allowed].any()
        assert mask.numpy()[:, allowed].any()


# ------------------------------------------------------------------ ConvLSTM (Task C, grid)
CLSTM = ("convlstm_1x1", "convlstm_3x3")
CLSTM_HP = {"hidden": 8, "layers": 1, "dropout": 0.1, "batch_size": 32}


def test_cropped_grid_holds_every_occupied_cell(d):
    from src.grid.build import build_grid
    g = build_grid(d)
    c = g.crop(1)
    assert c.cells["occupied"].sum() == g.cells["occupied"].sum()
    assert (c.H, c.W) == (26, 18) and len(c.cells) == c.H * c.W
    occ = c.cells[c.cells["occupied"]]
    assert occ["row"].min() == 1 and occ["col"].min() == 1          # one cell of padding
    assert occ["row"].max() == c.H - 2 and occ["col"].max() == c.W - 2
    for a, (r, col, k) in c.index.items():                            # shifted consistently
        r0, c0, k0 = g.index[a]
        cell = c.cells[(c.cells["row"] == r) & (c.cells["col"] == col)].iloc[0]
        assert a in cell["approaches"] and k == k0
        assert cell.geometry.equals(g.cells[(g.cells["row"] == r0) & (g.cells["col"] == c0)].iloc[0].geometry)


def test_every_approach_has_its_own_grid_slot(d, c_ctx):
    """Every approach (all 15 targets among them) maps to exactly one (cell, heading) and back:
    scattering the origin inputs onto the grid and reading each approach's slot gives back
    its own deviation, mask, lags and same-day context."""
    from src.models.convlstm import task_c_grid
    inp, F, tb = c_ctx
    c = D.cached(D.task_c_data, tb, F)
    g = task_c_grid(inp, c.nodes)
    r, col, k = D.grid_positions(g, c.nodes)
    assert len(set(zip(r, col, k))) == len(c.nodes) == 22
    assert set(S.load_targets()) <= set(c.nodes)
    occ = np.zeros((g.H, g.W), bool)
    occ[r, col] = True
    o = np.arange(0, c.n_origins, 97)
    seq, static, target = c.origin_inputs(o)
    gs, gst, gt = c.grid_inputs(o, g)
    nd, f = D.N_HEAD_DIRS, D.C_SEQ
    for j, name in enumerate(D.G_SEQ_DIR):
        _equal(gs[:, :, j * nd + k, r, col], seq[..., f.index(name)])
    no_app = gs[0, 0, len(D.G_SEQ_DIR) * nd + len(D.G_SEQ_CELL):][:nd]
    assert no_app.sum() == g.H * g.W * nd - len(c.nodes) and not no_app[k, r, col].any()
    _equal(gst[:, -1], np.broadcast_to(occ, gst[:, -1].shape).astype(np.float32))
    for j, name in enumerate(D.C_CONTEXT):
        _equal(gst[:, j * nd + k, r, col], static[..., len(D.C_STATIC) + j])
    per_h = nd * len(D.G_TARGET_DIR) + len(D.G_TARGET_CELL)
    tc = D.C_TARGET + D.C_TARGET_EXTRA
    for h in range(target.shape[2]):
        for j, name in enumerate(D.G_TARGET_DIR):
            _equal(gt[:, h * per_h + j * nd + k, r, col], target[:, :, h, tc.index(name)])
    # direction channels are 0 where there is no approach
    empty = np.ones((nd, g.H, g.W), bool)
    empty[k, r, col] = False
    assert not gs[:, :, :nd][:, :, empty].any()


@pytest.mark.parametrize("name", CLSTM)
def test_convlstm_ignores_the_future(d, c_ctx, name):
    """The guard on the grid input: counts after a cut-off change neither the grid inputs nor any
    prediction for earlier origins."""
    from src.models.convlstm import task_c_grid
    inp, F, tb = c_ctx
    m = registry.get(name, "C")(seed=0, **CLSTM_HP).fit(inp, F, "train", epochs=1, train_batch=tb)
    cut = pd.Timestamp("2026-10-25 12:00", tz="Asia/Karachi")
    o = S.load_forecast_origins("test")
    o = o[o["origin_bin"] <= cut]
    d2 = copy.copy(d)
    cc = d["counts_15min"].copy()
    cc.loc[cc["bin"] > cut, "count"] = 9999.0
    d2["counts_15min"] = cc
    b0, b1 = (S.forecast_batches(x, "test", origins=o) for x in (d, d2))
    c0, c1 = D.task_c_data(b0, F), D.task_c_data(b1, F)
    g = task_c_grid(inp, c0.nodes)
    for x0, x1 in zip(c0.grid_inputs(np.arange(c0.n_origins), g), c1.grid_inputs(np.arange(c1.n_origins), g)):
        _equal(x0, x1)
    _equal(m.predict(b0, F)["y_hat"], m.predict(b1, F)["y_hat"])


@pytest.mark.parametrize("name", CLSTM)
def test_convlstm_same_seed_same_predictions(d, c_ctx, name, tmp_path):
    """Reproducible at the threads the runs use (4), and after save / load."""
    inp, F, tb = c_ctx
    b = S.forecast_batches(d, "val", origins=S.load_forecast_origins("val"))
    cls = registry.get(name, "C")
    fit = lambda s: cls(seed=s, threads=4, **CLSTM_HP).fit(inp, F, "train", epochs=2, train_batch=tb)  # noqa: E731
    m1, m2 = fit(0), fit(0)
    p1 = m1.predict(b, F)["y_hat"].to_numpy()
    _equal(p1, m2.predict(b, F)["y_hat"].to_numpy())
    assert not np.array_equal(p1, fit(1).predict(b, F)["y_hat"].to_numpy())
    _equal(p1, cls.load(m1.save(tmp_path / "m.pt")).predict(b, F)["y_hat"].to_numpy())


def test_convlstm_variants_differ_only_in_the_kernel(d, c_ctx):
    """1x1 vs 3x3: same inputs, settings and parameter names; a 3x3 kernel whose off-centre taps
    are zero computes exactly what the 1x1 model computes; the 1x1 model's output at a cell does
    not depend on any other cell."""
    import torch
    inp, F, tb = c_ctx
    mk = lambda n: registry.get(n, "C")(seed=0, **CLSTM_HP).prepare(inp, F, "train", train_batch=tb)  # noqa: E731
    a, b = mk("convlstm_1x1"), mk("convlstm_3x3")
    assert a.hp == b.hp and {k: v for k, v in a.dims.items() if k != "kernel"} == \
        {k: v for k, v in b.dims.items() if k != "kernel"}
    sa, sb = a.net.state_dict(), b.net.state_dict()
    assert set(sa) == set(sb)
    diff = [k for k in sa if sa[k].shape != sb[k].shape]
    assert diff and all(k.startswith("cells.") and k.endswith("conv.weight") for k in diff)
    with torch.no_grad():
        new = {k: v.clone() for k, v in sa.items()}
        for k in diff:
            w = torch.zeros_like(sb[k])
            w[..., 1, 1] = sa[k][..., 0, 0]
            new[k] = w
        b.net.load_state_dict(new)
    x = [torch.from_numpy(v) for v in a.data.grid_inputs(np.arange(8), a.grid)]
    a.net.eval(), b.net.eval()
    with torch.no_grad():
        ya = a.net(*x)
        torch.testing.assert_close(ya, b.net(*x))
        x2 = [v.clone() for v in x]
        x2[0][..., 0, 0] += 5.0          # change one (empty, corner) cell only
        y2 = a.net(*x2)
    same = torch.ones(ya.shape[-2:], dtype=torch.bool)
    same[0, 0] = False
    assert torch.equal(ya[..., same], y2[..., same])
    assert not torch.equal(ya[..., 0, 0], y2[..., 0, 0])


def test_convlstm_loss_only_on_target_approaches(d, c_ctx):
    inp, F, tb = c_ctx
    m = registry.get("convlstm_3x3", "C")(seed=0, **CLSTM_HP).prepare(inp, F, "train", train_batch=tb)
    targets = set(S.load_targets())
    allowed = np.array([n in targets for n in m.data.nodes])
    for *_, mask in m.batches(0):
        assert not mask.numpy()[:, ~allowed].any()
        assert mask.numpy()[:, allowed].any()


# ------------------------------------------------------------------ WAPE-aligned loss
def test_wape_loss_equals_scored_wape():
    """loss: wape on a toy batch = evaluate.metrics WAPE of the counts base + s * r (observed
    target bins only); huber / mse ignore scale and base."""
    import torch
    from src.evaluate import metrics
    from src.models.train import masked_loss
    rng = np.random.default_rng(0)
    r, r_hat = rng.normal(0, 0.3, (6, 3)), rng.normal(0, 0.3, (6, 3))
    s = np.broadcast_to(rng.uniform(50, 300, (6, 1)), (6, 3)).copy()
    base = rng.uniform(100, 600, (6, 3))
    m = rng.random((6, 3)) > 0.3
    y, y_hat = base + s * r, base + s * r_hat
    want = metrics(y[m], y_hat[m], np.ones(m.sum(), bool))["WAPE"]
    T = lambda a: torch.tensor(a, dtype=torch.float64)  # noqa: E731
    got = masked_loss(T(r_hat), T(r), torch.tensor(m), "wape", scale=T(s), base=T(base))
    assert abs(float(got) - want) < 1e-12
    r2 = np.where(m, r, 999.0)                       # unobserved bins never count
    assert abs(float(masked_loss(T(r_hat), T(r2), torch.tensor(m), "wape", scale=T(s), base=T(base))) - want) < 1e-12
    with pytest.raises(ValueError):
        masked_loss(T(r_hat), T(r), torch.tensor(m), "wape")


@pytest.mark.parametrize("task", ["A", "B", "C"])
def test_every_training_batch_carries_scale_and_base(d, c_ctx, task):
    """loss: wape trains for every MLP task; for Task C the batch's base + s * r is the count."""
    from src.data.features import build_features
    kw = {"A": {"mask": S.load_gap_masks("test", 0)}, "B": {"fold": S.load_folds()[0]}, "C": {}}[task]
    inp = S.model_inputs(d, task, **kw)
    F = build_features(inp, "train")
    ctx = {"train_batch": c_ctx[2]} if task == "C" else {}
    m = registry.get("mlp", task)(seed=0, hidden=8, loss="wape").fit(inp, F, "train", epochs=1, **ctx)
    assert np.isfinite(m.history.epochs[0]["train_loss"])
    if task == "C":
        dd = m.data
        b = next(iter(m.batches(0)))
        y, mask, s, base = b[1].numpy(), b[2].numpy(), b[3].numpy(), b[4].numpy()
        assert (s[mask] > 0).all() and (base[mask] >= 0).all()
        counts = (base + s * y)[mask]
        tb = c_ctx[2]
        assert counts.min() >= -1e-3 and counts.max() <= np.nanmax(tb.y) + 1e-3
        assert dd.ob_base.shape == dd.ob_y.shape


# ------------------------------------------------------------------ ConvLSTM v2 (shared weights)
CLSTM2 = ("convlstm2_1x1", "convlstm2_3x3")
CLSTM2_HP = {"hidden": 8, "layers": 1, "dropout": 0.0, "batch_size": 32}


def test_convlstm2_slots_map_every_approach_and_back(d, c_ctx):
    """Every approach owns exactly one (heading slot, row, col); reading its slot gives back its
    own deviation, mask, lags, same-day context and road features; empty slots are 0 with
    no_approach = 1; the slot heading plane is the nominal heading."""
    from src.models.convlstm import task_c_grid
    inp, F, tb = c_ctx
    c = D.cached(D.task_c_data, tb, F)
    g = task_c_grid(inp, c.nodes)
    r, col, k = D.grid_positions(g, c.nodes)
    assert len(set(zip(k, r, col))) == len(c.nodes) == 22
    o = np.arange(0, c.n_origins, 97)
    seq, static, target = c.origin_inputs(o)
    gs, gst, gt = c.slot_inputs(o, g)
    assert gs.shape[1] == gst.shape[1] == gt.shape[1] == D.N_HEAD_DIRS
    for j, name in enumerate(D.G2_SEQ_OWN):
        _equal(np.moveaxis(gs[:, k, :, j, r, col], 0, -1), seq[..., D.C_SEQ.index(name)])
    sc = D.C_STATIC + D.C_CONTEXT
    names = D.G2_STATIC_OWN + D.G2_STATIC_SLOT + D.G2_STATIC_CELL
    for j, name in enumerate(names):
        v = gst[:, k, j, r, col]                            # [b, N] (all indices advanced)
        if name in sc:
            _equal(v, static[..., sc.index(name)])
        elif name == "no_approach":
            assert not v.any() and gst[:, :, j].sum() == len(o) * (4 * g.H * g.W - 22)
        elif name == "occupied":
            assert v.all()
        else:
            ang = np.deg2rad(90.0 * k)
            np.testing.assert_allclose(v, np.broadcast_to(np.sin(ang) if name.endswith("sin") else np.cos(ang), v.shape),
                                       atol=1e-7)
    assert set(D.G2_ROAD) == set(D.C_STATIC) - {"heading_sin", "heading_cos"}
    tc = D.C_TARGET + D.C_TARGET_EXTRA
    per_h = len(D.G2_TARGET_OWN) + len(D.G2_TARGET_CELL)
    for h in range(target.shape[2]):
        for j, name in enumerate(D.G2_TARGET_OWN):
            _equal(gt[:, k, h * per_h + j, r, col], target[:, :, h, tc.index(name)])
    empty = np.ones((4, g.H, g.W), bool)
    empty[k, r, col] = False
    own = [D.G2_STATIC_OWN.index(n) for n in D.C_CONTEXT + D.G2_ROAD]
    assert not gs[:, :, :, :len(D.G2_SEQ_OWN)].transpose(0, 2, 3, 1, 4, 5)[..., empty].any()
    assert not gst[:, :, own].transpose(0, 2, 1, 3, 4)[..., empty].any()


def test_convlstm2_shares_weights_across_headings(d, c_ctx):
    """One set of weights for all 4 heading slots: the head outputs H values per slot (not
    H x 4), and swapping two slots' inputs swaps their outputs."""
    import torch
    inp, F, tb = c_ctx
    m = registry.get("convlstm2_3x3", "C")(seed=0, **CLSTM2_HP).prepare(inp, F, "train", train_batch=tb)
    assert m.net.head[-1].out_channels == m.dims["H"]
    x = m._inputs(m.data, np.arange(4))
    m.net.eval()
    with torch.no_grad():
        y = m.net(*x)
        y2 = m.net(*[v[:, [2, 1, 0, 3]] for v in x])
    torch.testing.assert_close(y[:, [2, 1, 0, 3]], y2)


def test_convlstm2_compact_equals_full_grid(d, c_ctx):
    """1x1 kernels: evaluating only the approach slots gives the full-grid numbers."""
    import torch
    inp, F, tb = c_ctx
    m = registry.get("convlstm2_1x1", "C")(seed=0, **CLSTM2_HP).prepare(inp, F, "train", train_batch=tb)
    o = np.arange(0, 40)
    m.net.eval()
    with torch.no_grad():
        full = m.to_nodes(m.net(*m._inputs(m.data, o, compact=False)), m.data.nodes, compact=False)
        comp = m.to_nodes(m.net(*m._inputs(m.data, o)), m.data.nodes)
    torch.testing.assert_close(full, comp, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("name", CLSTM2)
def test_convlstm2_ignores_the_future(d, c_ctx, name):
    from src.models.convlstm import task_c_grid
    inp, F, tb = c_ctx
    m = registry.get(name, "C")(seed=0, **CLSTM2_HP).fit(inp, F, "train", epochs=1, train_batch=tb)
    cut = pd.Timestamp("2026-10-25 12:00", tz="Asia/Karachi")
    o = S.load_forecast_origins("test")
    o = o[o["origin_bin"] <= cut]
    d2 = copy.copy(d)
    cc = d["counts_15min"].copy()
    cc.loc[cc["bin"] > cut, "count"] = 9999.0
    d2["counts_15min"] = cc
    b0, b1 = (S.forecast_batches(x, "test", origins=o) for x in (d, d2))
    c0, c1 = D.task_c_data(b0, F), D.task_c_data(b1, F)
    g = task_c_grid(inp, c0.nodes)
    for x0, x1 in zip(c0.slot_inputs(np.arange(c0.n_origins), g), c1.slot_inputs(np.arange(c1.n_origins), g)):
        _equal(x0, x1)
    _equal(m.predict(b0, F)["y_hat"], m.predict(b1, F)["y_hat"])


@pytest.mark.parametrize("name", CLSTM2)
def test_convlstm2_same_seed_same_predictions(d, c_ctx, name, tmp_path):
    inp, F, tb = c_ctx
    b = S.forecast_batches(d, "val", origins=S.load_forecast_origins("val"))
    cls = registry.get(name, "C")
    fit = lambda s: cls(seed=s, threads=4, **CLSTM2_HP).fit(inp, F, "train", epochs=1, train_batch=tb)  # noqa: E731
    m1, m2 = fit(0), fit(0)
    p1 = m1.predict(b, F)["y_hat"].to_numpy()
    _equal(p1, m2.predict(b, F)["y_hat"].to_numpy())
    assert not np.array_equal(p1, fit(1).predict(b, F)["y_hat"].to_numpy())
    _equal(p1, cls.load(m1.save(tmp_path / "m.pt")).predict(b, F)["y_hat"].to_numpy())


# ------------------------------------------------------------------ masked U-Net (Task A, grid)
UNET = ("unet_1x1", "unet_3x3")
UNET_ALL = UNET + ("unet2_corr_1x1", "unet2_corr_3x3", "unet3d_1", "unet3d_3")
UNET_HP = {"base": 8, "passes": 1, "batch_size": 8, "threads": 1}


@pytest.fixture(scope="module")
def a_ctx(d):
    inp = S.model_inputs(d, "A", mask=S.load_gap_masks("test", 0))
    return inp, build_features(inp, "train")


@pytest.mark.parametrize("name", UNET_ALL)
def test_unet_frozen_mask_bins_are_never_targets(d, a_ctx, name):
    """Training targets (several epochs of synthetic blocks and dropped approach-days) never fall
    on a bin of a frozen validation or test mask, even inside the training period (val2), and
    only on target approaches."""
    inp, F = a_ctx
    m = registry.get(name, "A")(seed=0, **UNET_HP).prepare(inp, F, "train")
    nt = m.data.nt
    frozen = nt.days(D.frozen_mask_bins(nt.nodes, nt.bins))[m.train_days].transpose(0, 2, 1)
    targets = set(S.load_targets())
    other = np.array([n not in targets for n in nt.nodes])
    assert frozen.any()
    for e in range(3):
        mask = np.concatenate([b[2].numpy() for b in m.batches(e)])     # shuffled days: compare totals
        lm = m.loss_mask(m.training_hide(e))
        assert mask.sum() == lm.sum() > 0
        assert not (lm & frozen).any()
        assert not lm[:, other].any()


def test_unet_hidden_bins_are_invisible(d, a_ctx):
    """A hidden bin has deviation 0 and mask 0 in the input, and its count does not change the
    input at all (neither do frozen-mask bins at prediction time)."""
    inp, F = a_ctx
    m = registry.get("unet_3x3", "A")(seed=0, **UNET_HP).prepare(inp, F, "train")
    nt = m.data.nt
    days = m.train_days[:6]
    hide = m.training_hide(0)[:6]
    x = D.day_grid_inputs(nt, days, m.grid, hide)
    ch = D.a_grid_channels()
    r, c, k = D.grid_positions(m.grid, nt.nodes)
    for di, n, b in zip(*np.nonzero(hide)):
        assert x[di, ch.index(f"dev[{k[n]}]@{b}"), r[n], c[n]] == 0
        assert x[di, ch.index(f"mask[{k[n]}]@{b}"), r[n], c[n]] == 0
    nt2 = copy.copy(nt)
    nt2.x = nt.x.copy()
    T = (days[:, None, None] * 52 + np.arange(52)[None, None, :]).repeat(len(nt.nodes), 1)   # [b, N, 52]
    N = np.broadcast_to(np.arange(len(nt.nodes))[None, :, None], T.shape)
    nt2.x[T[hide], N[hide], D.DEV] += 5.0
    _equal(x, D.day_grid_inputs(nt2, days, m.grid, hide))
    # frozen test-mask bins are not visible at prediction time either
    t, n = nt.index(S.load_gap_masks("test", 0))
    assert not nt.x[t, n, D.MASK].any() and not nt.x[t, n, D.DEV].any()


def test_unet_slot_mapping_round_trip(d, a_ctx):
    """Every approach has exactly one (heading, row, col) slot; nodes -> grid -> nodes is the
    identity; the deviation channel at an approach's slot is that approach's deviation."""
    inp, F = a_ctx
    m = registry.get("unet_1x1", "A")(seed=0, **UNET_HP).prepare(inp, F, "train")
    nt, g = m.data.nt, m.grid
    r, c, k = D.grid_positions(g, nt.nodes)
    assert len(set(zip(k, r, c))) == len(nt.nodes)
    v = np.random.default_rng(0).normal(size=(3, len(nt.nodes), 52)).astype(np.float32)
    G = D.nodes_to_grid(v, g, nt.nodes)
    assert G.shape == (3, 4 * 52, g.H, g.W)
    assert np.count_nonzero(np.abs(G).sum((0, 1))) == len({(a, b) for a, b in zip(r, c)})
    _equal(D.grid_to_nodes(G, g, nt.nodes), v)
    import torch
    _equal(D.grid_to_nodes(torch.from_numpy(G), g, nt.nodes).numpy(), v)
    days = m.train_days[:2]
    x = D.day_grid_inputs(nt, days, g)
    dev = nt.days(nt.x)[days][..., D.DEV].transpose(0, 2, 1)             # [b, N, 52]
    _equal(D.grid_to_nodes(x[:, :4 * 52], g, nt.nodes), dev)
    assert x.shape[1] == len(D.a_grid_channels()) == m.dims["n_in"]


def test_unet_1x1_has_no_spatial_receptive_field(d, a_ctx):
    """unet_1x1: changing every input of one cell changes no other cell's output; unet_3x3 does."""
    import torch
    inp, F = a_ctx
    out = {}
    for name in UNET:
        m = registry.get(name, "A")(seed=0, **UNET_HP).prepare(inp, F, "train")
        x = torch.from_numpy(D.day_grid_inputs(m.data.nt, m.train_days[:2], m.grid))
        r, c, _ = D.grid_positions(m.grid, m.data.nt.nodes)
        x2 = x.clone()
        x2[:, :, r[0], c[0]] += 3.0
        with torch.no_grad():
            m.net.eval()
            diff = (m.net(x2) - m.net(x)).abs().sum((0, 1)).numpy()
        diff[r[0], c[0]] = 0
        out[name] = diff.max()
    assert out["unet_1x1"] == 0
    assert out["unet_3x3"] > 0


@pytest.mark.parametrize("name", UNET_ALL)
def test_unet_same_seed_same_predictions(d, a_ctx, name, tmp_path):
    inp, F = a_ctx
    rows = E.prediction_rows(d, "A", "test", seed=0)
    cls = registry.get(name, "A")
    fit = lambda s: cls(seed=s, **UNET_HP).fit(inp, F, "train", epochs=2)  # noqa: E731
    m1, m2 = fit(0), fit(0)
    p1 = m1.predict(inp, F, rows, seed=0)["y_hat"].to_numpy()
    _equal(p1, m2.predict(inp, F, rows, seed=0)["y_hat"].to_numpy())
    assert not np.array_equal(p1, fit(1).predict(inp, F, rows, seed=0)["y_hat"].to_numpy())
    _equal(p1, cls.load(m1.save(tmp_path / "m.pt")).predict(inp, F, rows, seed=0)["y_hat"].to_numpy())


def test_task_a_training_data_is_the_same_for_every_mask_seed(d):
    """Runner(train_seeds=...) trains one model per training seed on mask seed 0's inputs and lets
    it predict every mask seed: valid because the training data do not depend on the mask seed."""
    for split, fit in (("val", "train_tune"), ("test", "train")):
        ref = None
        for k in S.SEEDS:
            inp = S.model_inputs(d, "A", mask=S.load_gap_masks(split, k))
            m = registry.get("unet_1x1", "A")(seed=0, **UNET_HP).prepare(inp, build_features(inp, fit), fit)
            got = [b for b in m.batches(0)]
            if ref is None:
                ref = got
            else:
                for b0, b1 in zip(ref, got):
                    for t0, t1 in zip(_flat(b0), _flat(b1)):
                        _equal(t0.numpy(), t1.numpy())


def _flat(batch):
    for t in batch:
        yield from (t if isinstance(t, tuple) else (t,))


# ------------------------------------------------------------------ Task A v2: baseline fills, 3-D U-Net
def _hide_perturbed(nt, days, hide):
    """Copy of nt with every hidden bin's count (deviation and target) changed."""
    nt2 = copy.copy(nt)
    nt2.x, nt2.y = nt.x.copy(), nt.y.copy()
    T = (np.asarray(days)[:, None, None] * 52 + np.arange(52)[None, None, :]).repeat(len(nt.nodes), 1)
    N = np.broadcast_to(np.arange(len(nt.nodes))[None, :, None], T.shape)
    nt2.x[T[hide], N[hide], D.DEV] += 5.0
    nt2.y[T[hide], N[hide]] += 5.0
    return nt2


def test_day_fills_match_the_baselines(d):
    """data.day_fills reproduces the hybrid baseline and linear interpolation at the frozen
    validation-mask bins (same visible data, the hybrid's fitted basis)."""
    from src.baselines.gap_filling import HybridInterpLowRank, LinearInterpolation
    inp = S.model_inputs(d, "A", mask=S.load_gap_masks("val", 1))
    F = build_features(inp, "train_tune")
    rows = E.prediction_rows(d, "A", "val", seed=1)
    nt = D.node_tensors(inp, F)
    hyb = D.hybrid_setup(inp, F, "train_tune")
    t, n = nt.index(rows)
    days, inv = np.unique(t // 52, return_inverse=True)
    interp, hybrid = D.day_fills(nt, days, hyb)
    counts = lambda v: nt.base[t, n] + nt.scale[n] * v[inv.ravel(), n, t % 52]  # noqa: E731
    b = HybridInterpLowRank(rank=hyb["rank"], ridge=hyb["ridge"]).fit(inp, F, "train_tune")
    np.testing.assert_allclose(counts(hybrid), b._predict(inp, F, rows), atol=1e-2)
    np.testing.assert_allclose(counts(interp), LinearInterpolation().fit(inp, F, "train_tune")._predict(inp, F, rows),
                               atol=1e-2)


@pytest.mark.parametrize("name", ["unet2_corr_3x3", "unet3d_3"])
def test_fill_planes_never_see_hidden_bins(d, a_ctx, name):
    """With synthetic hidden blocks, changing the hidden bins' counts changes no input (deviation,
    mask, interpolation or hybrid fill planes) and not the hybrid fill the correction is added to."""
    inp, F = a_ctx
    m = registry.get(name, "A")(seed=0, **UNET_HP).prepare(inp, F, "train")
    nt = m.data.nt
    days = m.train_days[:4]
    hide = m.training_hide(0)[:4]
    assert hide.any()
    inp1, add1 = m.day_batch(nt, days, hide)
    inp2, add2 = m.day_batch(_hide_perturbed(nt, days, hide), days, hide)
    for a, b in zip(inp1, inp2):
        _equal(a.numpy(), b.numpy())
    _equal(add1, add2)
    # without the hide, the same change does reach the fills (the check has power)
    i3, _ = m.day_batch(_hide_perturbed(nt, days, hide), days)
    assert not np.array_equal(inp1[0].numpy(), i3[0].numpy())


def test_unet2_corr_starts_as_the_hybrid(d, a_ctx):
    """The correction head starts at 0: an untrained unet2_corr predicts the hybrid's fill."""
    from src.baselines.gap_filling import HybridInterpLowRank
    inp, F = a_ctx
    rows = E.prediction_rows(d, "A", "test", seed=0)
    m = registry.get("unet2_corr_1x1", "A")(seed=0, **UNET_HP).prepare(inp, F, "train")
    hyb = m.dims["hybrid"]
    b = HybridInterpLowRank(rank=hyb["rank"], ridge=hyb["ridge"]).fit(inp, F, "train")
    np.testing.assert_allclose(m.predict(inp, F, rows)["y_hat"].to_numpy(), b._predict(inp, F, rows), atol=1e-2)


def test_unet3d_1_is_cell_local_and_compact_is_exact(d, a_ctx):
    """unet3d_1 (1 x 1 spatial kernels): evaluated only at the occupied cells it gives the same
    outputs as on the full grid, and changing one cell's inputs changes no other cell's output."""
    import torch
    inp, F = a_ctx
    m = registry.get("unet3d_1", "A")(seed=0, **UNET_HP).prepare(inp, F, "train")
    nt = m.data.nt
    days = m.train_days[:2]
    fills = D.day_fills(nt, days, m.dims["hybrid"])
    m.nodes = list(nt.nodes)
    (xc,) = m.make_inputs(nt, days, None, fills, compact=True)
    (xf,) = m.make_inputs(nt, days, None, fills, compact=False)
    m.net.eval()
    with torch.no_grad():
        oc = m.to_nodes(m.net(xc), compact=True)
        of = m.to_nodes(m.net(xf), compact=False)
        np.testing.assert_allclose(oc.numpy(), of.numpy(), atol=1e-5)
        r, c, _ = D.grid_positions(m.grid, nt.nodes)
        x2 = xf.clone()
        x2[..., r[0], c[0]] += 3.0
        diff = (m.net(x2) - m.net(xf)).abs().sum((0, 1, 2)).numpy()
    assert diff[r[0], c[0]] > 0
    diff[r[0], c[0]] = 0
    assert diff.max() == 0


@pytest.mark.parametrize("name", ["unet_1x1", "unet2_corr_1x1", "unet3d_1"])
def test_zero_dev_removes_every_count_input(d, a_ctx, name):
    """The sanity check's zero_dev: every input computed from visible counts is 0 (deviations,
    fill planes, the hybrid fill under the correction); masks and features are unchanged."""
    inp, F = a_ctx
    m = registry.get(name, "A")(seed=0, **UNET_HP).prepare(inp, F, "train")
    nt = m.data.nt
    days = m.train_days[:2]
    (x,), add = m.day_batch(nt, days)
    m.zero_dev = True
    (z,), add0 = m.day_batch(nt, days)
    assert not add0.any()
    x, z = x.numpy(), z.numpy()
    if name == "unet3d_1":   # channels: dev x 4, mask x 4, low_light x 4, hybrid x 4, ...
        assert not z[:, :4].any() and not z[:, 12:16].any()
        _equal(x[:, 4:12], z[:, 4:12]) and _equal(x[:, 16:], z[:, 16:])
    else:
        nd = 4 * 52
        n1 = len(D.a_grid_channels())
        assert not z[:, :nd].any() and not z[:, n1:].any()
        _equal(x[:, nd:n1], z[:, nd:n1])
        assert x[:, :nd].any()


# ------------------------------------------------------------------ GRIN (Task A, graph)
GRIN = ("grin_none", "grin_movements", "grin_corr", "grin_none_corr")
GRIN_HP = {"hidden": 8, "order": 2, "passes": 1, "batch_size": 8, "threads": 1}


def _grin(a_ctx, name, **kw):
    inp, F = a_ctx
    return registry.get(name, "A")(seed=0, **{**GRIN_HP, **kw}).prepare(inp, F, "train")


def _grin_out(m, nt, days, hide=None):
    import torch
    inp, add = m.day_batch(nt, days, hide)
    m.net.eval()
    with torch.no_grad():
        return m.forward(inp).numpy() + add


@pytest.mark.parametrize("name", GRIN)
def test_grin_frozen_mask_bins_are_never_targets(d, a_ctx, name):
    m = _grin(a_ctx, name)
    nt = m.data.nt
    frozen = nt.days(D.frozen_mask_bins(nt.nodes, nt.bins))[m.train_days].transpose(0, 2, 1)
    for e in range(2):
        mask = np.concatenate([b[2].numpy() for b in m.batches(e)])
        lm = m.loss_mask(m.training_hide(e))
        assert mask.sum() == lm.sum() > 0 and not (lm & frozen).any()


@pytest.mark.parametrize("name", ["grin_movements", "grin_corr", "grin_none_corr"])
def test_grin_hidden_bins_are_invisible(d, a_ctx, name):
    """Hidden bins: deviation 0, mask 0, and their counts change no input (deviation, mask,
    features incl. the hybrid fill) and no output."""
    m = _grin(a_ctx, name)
    nt = m.data.nt
    days = m.train_days[:4]
    hide = m.training_hide(0)[:4]
    (x, vis, f), add = m.day_batch(nt, days, hide)
    h = hide.transpose(0, 2, 1)
    assert not x.numpy()[h].any() and not vis.numpy()[h].any()
    nt2 = _hide_perturbed(nt, days, hide)
    (x2, vis2, f2), add2 = m.day_batch(nt2, days, hide)
    for a, b in ((x, x2), (vis, vis2), (f, f2)):
        _equal(a.numpy(), b.numpy())
    _equal(add, add2)
    _equal(_grin_out(m, nt, days, hide), _grin_out(m, nt2, days, hide))


def test_grin_uses_only_the_days_own_visible_data(d, a_ctx):
    """The backward direction starts from a zero state at the END OF THE DAY: changing every count
    of the other days changes nothing, while a visible bin late in the day does change the
    estimates of earlier bins (both directions are used)."""
    m = _grin(a_ctx, "grin_movements")
    nt = m.data.nt
    days = m.train_days[3:5]
    ref = _grin_out(m, nt, days)
    nt2 = copy.copy(nt)
    nt2.x, nt2.y = nt.x.copy(), nt.y.copy()
    other = np.ones(len(nt.bins), bool)
    other[(days[:, None] * 52 + np.arange(52)).ravel()] = False
    nt2.x[other, :, D.DEV] += 3.0
    nt2.y[other] += 3.0
    _equal(ref, _grin_out(m, nt2, days))
    # a late visible bin moves an earlier estimate (backward pass)
    dev = nt.days(nt.x)[days][..., D.MASK]                     # [b, 52, N]
    di, t, n = [v[-1] for v in np.nonzero(dev[:, 40:, :] > 0)]
    nt3 = copy.copy(nt)
    nt3.x = nt.x.copy()
    nt3.x[days[di] * 52 + 40 + t, n, D.DEV] += 3.0
    out3 = _grin_out(m, nt3, days)
    assert np.abs(out3[di, :, :40 + t] - ref[di, :, :40 + t]).max() > 0


def test_grin_none_shares_nothing_between_approaches(d, a_ctx):
    """grin_none (identity adjacency): changing one approach's inputs changes no other approach's
    output; grin_movements does pass information along the graph."""
    out = {}
    for name in ("grin_none", "grin_movements"):
        m = _grin(a_ctx, name)
        nt = m.data.nt
        days = m.train_days[:2]
        assert (len(m.dims["supports"]) == 0) == (name == "grin_none")
        ref = _grin_out(m, nt, days)
        nt2 = copy.copy(nt)
        nt2.x = nt.x.copy()
        j = m.dims["target_nodes"][0]
        nt2.x[:, j, D.DEV] += 3.0
        nt2.x[:, j, D.MASK] = 1.0
        diff = np.abs(_grin_out(m, nt2, days) - ref).max((0, 2))
        assert diff[j] > 0
        diff[j] = 0
        out[name] = diff.max()
    assert out["grin_none"] == 0
    assert out["grin_movements"] > 0


@pytest.mark.parametrize("name", GRIN)
def test_grin_same_seed_same_predictions(d, a_ctx, name, tmp_path):
    inp, F = a_ctx
    rows = E.prediction_rows(d, "A", "test", seed=0)
    cls = registry.get(name, "A")
    fit = lambda s: cls(seed=s, **GRIN_HP).fit(inp, F, "train", epochs=1)  # noqa: E731
    m1, m2 = fit(0), fit(0)
    p1 = m1.predict(inp, F, rows, seed=0)["y_hat"].to_numpy()
    _equal(p1, m2.predict(inp, F, rows, seed=0)["y_hat"].to_numpy())
    assert not np.array_equal(p1, fit(1).predict(inp, F, rows, seed=0)["y_hat"].to_numpy())
    _equal(p1, cls.load(m1.save(tmp_path / "m.pt")).predict(inp, F, rows, seed=0)["y_hat"].to_numpy())


def test_runner_train_seeds_cover_every_mask_seed(d):
    R = Runner(d, "A", train_seeds=[0, 1])
    ms = R.replicas(registry.get("unet_1x1", "A"), UNET_HP, "train_tune")
    assert [m.seed for m in ms] == [0, 1]
    p = R.predict(ms, "val")
    assert set(p["train_seed"]) == {0, 1} and set(p["seed"]) == set(S.SEEDS)
    for ts, g in p.groupby("train_seed"):
        assert not g.duplicated(["seed", "approach_id", "bin"]).any()
    e = E.score(R.mean_prediction(ms, "val"), d, "A", "val")
    assert e["headline"]["n_bins"] > 0


# ------------------------------------------------------------------ Task B: IGNNK and level regression
IGNNK = ["ignnk_dist", "ignnk_uniform"]
IGNNK_HP = {"window": 24, "hidden": 8, "order": 2, "batch_size": 8, "threads": 1}


def _b_ctx(dd, fold):
    inp = S.model_inputs(dd, "B", fold=fold)
    F = build_features(inp, "train")
    return inp, F, E.prediction_rows(dd, "B", "test", fold=fold)


@pytest.mark.parametrize("name", IGNNK)
@pytest.mark.parametrize("fold", [1, 5])
def test_ignnk_held_out_site_never_in_its_fold(d, name, fold):
    """The fold's real held-out site(s): not a training node, sample or target; changing their
    counts and camera fields changes no input, weight or prediction."""
    f = S.load_folds()[fold]
    d2 = _perturb(d, d["counts_15min"]["approach_id"].isin(f.held_out))
    cls = registry.get(name, "B")
    out = []
    for dd in (d, d2):
        inp, F, rows = _b_ctx(dd, fold)
        m = cls(seed=0, **IGNNK_HP).fit(inp, F, "train", epochs=1)
        out.append((m, m.params(), m.predict(inp, F, rows, fold=fold)))
    (m, p0, pr0), (m2, p1, pr1) = out
    nodes = [m.data.nt.nodes[i] for i in m.nodes]
    assert not set(nodes) & set(f.held_out)
    _equal(m.nodes, m2.nodes)
    _equal(m.Z, m2.Z)
    for k in p0:
        _equal(p0[k], p1[k])
    _equal(pr0["y_hat"], pr1["y_hat"])
    assert set(f.scored) <= set(pr0["approach_id"])


@pytest.mark.parametrize("kind", ["dist", "uniform"])
def test_ignnk_adjacency_uses_only_coordinates_and_heading(d, kind):
    """The graph of a fold, including the held-out node, depends on coordinates and headings
    only: scrambling every other column of the approaches table changes nothing."""
    from src.models.ignnk import adjacency
    from src.baselines.common import site_xy
    f = S.load_folds()[2]
    inp, F, rows = _b_ctx(d, 2)
    m = registry.get(f"ignnk_{kind}", "B")(seed=0, **IGNNK_HP)
    ids = sorted(set(inp["approaches"]["approach_id"]))
    P = m.graph(inp, ids).numpy()
    inp2 = dict(inp)
    a = inp["approaches"].copy()
    keep = {"approach_id", "lat", "lon", "heading_deg"}
    rng = np.random.default_rng(0)
    for c in a.columns:
        if c not in keep:
            a[c] = a[c].to_numpy()[rng.permutation(len(a))]
    inp2["approaches"] = a
    _equal(P, m.graph(inp2, ids).numpy())
    xy = site_xy(inp["approaches"]).reindex(ids)
    noisy = xy.assign(road_class="x", site_id=0, hs=9.0, hc=9.0)
    _equal(adjacency(xy, kind), adjacency(noisy, kind))
    h = ids.index(f.scored[0])
    assert P[h, h] == 0 and np.isclose(P[h].sum(), 1.0)
    if kind == "uniform":
        assert np.allclose(P[h][np.arange(len(ids)) != h], 1 / (len(ids) - 1))


def test_ignnk_pseudo_new_sites_hide_whole_sites(d):
    inp, F, rows = _b_ctx(d, 2)
    m = registry.get("ignnk_dist", "B")(seed=0, **IGNNK_HP).prepare(inp, F, "train")
    hide = m.training_hide(0, 0)
    for row in hide:
        sites = set(m.sites[row])
        assert 1 <= len(sites) <= 3
        assert row[np.isin(m.sites, list(sites))].all()      # every approach of a hidden site
    b = next(iter(m.batches(0)))
    x, y, mask = b[0].numpy(), b[1].numpy(), b[2].numpy()
    W = m.hp["window"]
    h = hide[torch_order(m, 0)][: len(x)]
    assert not x[..., :2 * W][h].any()                       # hidden: no count, no mask
    assert not mask[~h].any() and mask[h].any()              # loss on hidden approaches only


def torch_order(m, epoch):
    """The sample order of the first pass of `epoch` (as in IGNNK.batches)."""
    import torch
    g = torch.Generator().manual_seed(m.seed)
    return torch.randperm(len(m.samples), generator=g).numpy()


@pytest.mark.parametrize("name", IGNNK)
def test_ignnk_same_seed_same_predictions(d, name, tmp_path):
    inp, F, rows = _b_ctx(d, 2)
    cls = registry.get(name, "B")
    m1, m2 = (cls(seed=0, **IGNNK_HP).fit(inp, F, "train", epochs=2) for _ in range(2))
    p1, p2 = (m.predict(inp, F, rows, fold=2)["y_hat"].to_numpy() for m in (m1, m2))
    _equal(p1, p2)
    p3 = cls(seed=1, **IGNNK_HP).fit(inp, F, "train", epochs=2).predict(inp, F, rows, fold=2)
    assert not np.array_equal(p1, p3["y_hat"].to_numpy())
    m3 = cls.load(m1.save(tmp_path / "m.pt"))
    _equal(p1, m3.predict(inp, F, rows, fold=2)["y_hat"].to_numpy())


def test_task_b_training_seeds_one_model_per_fold_and_seed(d):
    R = Runner(d, "B", seeds=[0], train_seeds=[0, 1])
    ms = R.replicas(registry.get("ignnk_uniform", "B"), {**IGNNK_HP, "max_epochs": 1}, "train_tune")
    assert sorted((m.seed, m.key) for m in ms) == sorted((s, f.fold) for s in (0, 1) for f in S.load_folds())
    groups = R.by_seed(ms)
    assert [sorted(m.key for m in g) for g in groups] == [[f.fold for f in S.load_folds()]] * 2
    p = R.predict(groups[0], "val")
    assert set(p["train_seed"]) == {0} and set(p["fold"]) == {f.fold for f in S.load_folds()}
    e, info = R.val_error(ms)
    assert np.isfinite(e) and set(info) == set(S.VAL_WINDOWS)


def test_level_regression_uses_only_static_facts(d):
    """Level features come from the allowed static columns only; scrambling every other column
    (counts-derived ones included) changes no feature and no prediction."""
    from src.models.level import ALLOWED_COLUMNS, LevelRegression, level_features
    assert set(ALLOWED_COLUMNS) == {"approach_id", "site_id", "core_lane_cameras", "road_lanes_osm",
                                    "road_class", "night_class", "heading_deg"}
    inp, F, rows = _b_ctx(d, 2)
    a = inp["approaches"].copy()
    rng = np.random.default_rng(1)
    for c in a.columns:
        if c not in ALLOWED_COLUMNS:
            a[c] = a[c].to_numpy()[rng.permutation(len(a))]
    pd.testing.assert_frame_equal(level_features(inp["approaches"]), level_features(a))
    ids = list(S.load_folds()[2].scored) + [S.NEW_CAMERA]
    p1 = LevelRegression().fit(inp["approaches"], F.median).predict(inp["approaches"], ids)
    p2 = LevelRegression().fit(a, F.median).predict(a, ids)
    _equal(p1, p2)
    # the held-out site's counts never reach it
    f = S.load_folds()[2]
    d2 = _perturb(d, d["counts_15min"]["approach_id"].isin(f.held_out))
    inp2, F2, _ = _b_ctx(d2, 2)
    lv = LevelRegression().fit(inp2["approaches"], F2.median)
    assert not set(lv.train_ids) & set(f.held_out)
    _equal(p1, lv.predict(inp2["approaches"], ids))


def test_level_regression_loso_respects_the_folds(d):
    """Groups are the folds' sites (4712 with 4713); a group's out-of-site predictions do not
    change when its own medians change."""
    from src.models.level import CANDIDATES, level_features, loso_predictions, site_groups
    a = d["approaches"]
    g = site_groups(a)
    assert g["4712-SN"] == g["4713-SN"] == g["4713-WE"] and g["3729-EW"] != g["4713-SN"]
    assert g.nunique() == len(S.load_folds())
    tr = d["counts_15min"]
    tr = tr[S.in_period(tr["bin"], "train") & tr["observed"]]
    med = tr.groupby("approach_id")["count"].median()
    ids = [x for x in S.load_targets() if med.get(x, 0) > 0]
    X, y = level_features(a).loc[ids], np.log(med[ids].astype(float))
    for name, spec in CANDIDATES:
        p = loso_predictions(X, y, g[ids], spec)
        grp = g[ids] == g["4713-SN"]
        y2 = y.copy()
        y2[grp] += 3.0
        p2 = loso_predictions(X, y2, g[ids], spec)
        np.testing.assert_allclose(p[grp], p2[grp], err_msg=name)
        assert not np.allclose(p[~grp], p2[~grp])


def test_task_b_bootstrap_scales_match_score(d, tmp_path):
    """paired_bootstrap's raw / norm / oracle WAPE equal score()'s WAPE, WAPE_norm and
    WAPE_oracle_scale; a prediction scaled by a constant per (fold, approach) has the same
    oracle-scale WAPE."""
    from src.baselines.new_sites import GlobalProfile
    parts = []
    for f in S.load_folds():
        inp, F, rows = _b_ctx(d, f.fold)
        parts.append(GlobalProfile().fit(inp, F, "train").predict(inp, F, rows, fold=f.fold))
    p = pd.concat(parts, ignore_index=True)
    q = p.copy()
    q["y_hat"] *= 1.5 + (q["fold"].astype(int) % 3) * 0.25
    for name, x in (("a", p), ("b", q)):
        (tmp_path / name).mkdir()
        x.to_parquet(tmp_path / name / "predictions.parquet", index=False)
    h = E.score(p, d, "B", "test")["headline"]
    for sc, k in (("raw", "WAPE"), ("norm", "WAPE_norm"), ("oracle", "WAPE_oracle_scale")):
        r = E.paired_bootstrap(tmp_path / "a", tmp_path / "b", "B", n=50, data=d, scale=sc)
        assert abs(r["WAPE_a"].iloc[0] - h[k]) < 1e-4, sc
        if sc == "oracle":
            assert abs(r["diff"].iloc[0]) < 1e-12
        else:
            assert r["diff"].iloc[0] != 0


# ------------------------------------------------------------------ chunk 8b
def test_grin_none_corr_starts_as_the_hybrid_and_zeroing_removes_counts(d, a_ctx):
    """grin_none_corr: both fill planes are input features, the head starts at 0 (an untrained
    model predicts the hybrid's fill), and zero_dev zeroes the deviations, both fill features and
    the hybrid fill under the correction while the other features stay."""
    from src.baselines.gap_filling import HybridInterpLowRank
    inp, F = a_ctx
    m = _grin(a_ctx, "grin_none_corr")
    assert m.dims["n_feat"] == _grin(a_ctx, "grin_none").dims["n_feat"] + 2
    assert len(m.dims["supports"]) == 0
    rows = E.prediction_rows(d, "A", "test", seed=0)
    hyb = m.dims["hybrid"]
    b = HybridInterpLowRank(rank=hyb["rank"], ridge=hyb["ridge"]).fit(inp, F, "train")
    np.testing.assert_allclose(m.predict(inp, F, rows)["y_hat"].to_numpy(), b._predict(inp, F, rows), atol=1e-2)
    nt = m.data.nt
    days = m.train_days[:2]
    (x, vis, f), add = m.day_batch(nt, days)
    m.zero_dev = True
    (x0, vis0, f0), add0 = m.day_batch(nt, days)
    assert x.numpy().any() and not x0.numpy().any() and not add0.any()
    assert f[..., -2:].numpy().any() and not f0[..., -2:].numpy().any()
    _equal(f[..., :-2].numpy(), f0[..., :-2].numpy())
    _equal(vis.numpy(), vis0.numpy())


CORR_C = ("tcn_corr", "mlp_corr")
CORR_HP = {"hidden": 8}


@pytest.mark.parametrize("name", CORR_C)
def test_corr_c_starts_as_ridge_ar_l1(d, c_ctx, name):
    """Untrained (head at 0), the correction model predicts ridge_ar_l1's forecast; the ridge is
    fitted on the model's fit period only (its coefficients are those of the baseline fitted
    there)."""
    from src.baselines.forecasting import PooledLADAR
    inp, F, tb = c_ctx
    b = S.forecast_batches(d, "val", origins=S.load_forecast_origins("val"))
    m = registry.get(name, "C")(seed=0, **CORR_HP).prepare(inp, F, "train", train_batch=tb)
    ref = PooledLADAR(alpha=m.hp["ridge_alpha"]).fit(inp, F, "train", train_batch=tb)
    for h, r in ref.models.items():
        np.testing.assert_allclose(m.dims["ridge"][str(h)], np.r_[r.coef_, r.intercept_])
    np.testing.assert_allclose(m.predict(b, F)["y_hat"].to_numpy(), ref.predict(b, F)["y_hat"].to_numpy(),
                               atol=1e-3)


@pytest.mark.parametrize("name", CORR_C)
def test_corr_c_ignores_the_future_and_reproduces(d, c_ctx, name, tmp_path):
    """Counts after a cut-off change no prediction for earlier origins (the ridge feature included);
    the same seed gives the same predictions, also after save / load."""
    inp, F, tb = c_ctx
    cls = registry.get(name, "C")
    fit = lambda s: cls(seed=s, **CORR_HP).fit(inp, F, "train", epochs=1, train_batch=tb)  # noqa: E731
    m = fit(0)
    cut = pd.Timestamp("2026-10-25 12:00", tz="Asia/Karachi")
    o = S.load_forecast_origins("test")
    o = o[o["origin_bin"] <= cut]
    d2 = copy.copy(d)
    cc = d["counts_15min"].copy()
    cc.loc[cc["bin"] > cut, "count"] = 9999.0
    d2["counts_15min"] = cc
    b0 = S.forecast_batches(d, "test", origins=o)
    p0 = m.predict(b0, F)["y_hat"].to_numpy()
    _equal(p0, m.predict(S.forecast_batches(d2, "test", origins=o), F)["y_hat"].to_numpy())
    _equal(p0, fit(0).predict(b0, F)["y_hat"].to_numpy())
    _equal(p0, cls.load(m.save(tmp_path / "m.pt")).predict(b0, F)["y_hat"].to_numpy())
    assert np.isfinite(p0).all()


def test_stack_weights_simplex_and_recovery():
    """The stacking LP returns non-negative weights summing to 1 and recovers a convex combination
    that fits exactly."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("stack_task_c", REPO_ROOT / "scripts" / "stack_task_c.py")
    st = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(st)
    rng = np.random.default_rng(0)
    P = rng.gamma(2.0, 50.0, size=(400, 5))
    w0 = np.array([0.5, 0.0, 0.3, 0.2, 0.0])
    w = st.fit_weights(P, P @ w0)
    assert (w >= 0).all() and abs(w.sum() - 1) < 1e-9
    np.testing.assert_allclose(w, w0, atol=1e-6)
    w = st.fit_weights(P, P[:, 1] * 3.0)          # best convex fit of an out-of-hull target
    assert (w >= 0).all() and abs(w.sum() - 1) < 1e-9


def test_weighted_level_regression_uses_visible_volumes_only(d):
    """The volume-weighted level regression: the held-out site has no volume (no observed count in
    its fold's inputs) and is never a training row; its counts change no prediction; the weights
    are the visible approaches' training volumes; LOSO groups are the folds' sites."""
    from src.models.level import LevelRegression, training_volume
    f = S.load_folds()[2]
    inp, F, _ = _b_ctx(d, 2)
    v = training_volume(inp, "train")
    assert not set(v.index) & set(f.held_out) and (v > 0).all()
    ids = list(f.scored) + [S.NEW_CAMERA]
    lw = LevelRegression(weighted=True).fit(inp["approaches"], F.median, volumes=v)
    assert not set(lw.train_ids) & set(f.held_out)
    assert all(lw.weights[a] == v[a] for a in lw.train_ids)
    p1 = lw.predict(inp["approaches"], ids)
    d2 = _perturb(d, d["counts_15min"]["approach_id"].isin(f.held_out))
    inp2, F2, _ = _b_ctx(d2, 2)
    p2 = LevelRegression(weighted=True).fit(inp2["approaches"], F2.median,
                                            volumes=training_volume(inp2, "train")).predict(inp2["approaches"], ids)
    _equal(p1, p2)
    with pytest.raises(ValueError):
        LevelRegression(weighted=True).fit(inp["approaches"], F.median)


# ------------------------------------------------------------------ chunk 8c
def test_crossfit_ridge_forecasts_are_out_of_block(d, c_ctx):
    """Cross-fitted training forecasts: changing every target of one day-block changes no forecast
    of that block (its ridge never saw them) but does change other blocks' forecasts; the blocks are
    5 contiguous runs of whole days covering the fit period."""
    from src.models.corr_c import day_blocks, ridge_crossfit_forecast
    inp, F, tb = c_ctx
    day = pd.DatetimeIndex(tb.origins["origin_bin"]).tz_convert(S.TZ).normalize().to_numpy()
    blocks = day_blocks(day)
    assert len(blocks) == 5 and sum(len(b) for b in blocks) == len(set(day))
    assert all(b[-1] < c[0] for b, c in zip(blocks, blocks[1:]))
    y0 = ridge_crossfit_forecast(inp, F, tb, period="train")
    tb2 = copy.copy(tb)
    inb = np.isin(day, blocks[2])
    tb2.y = np.where(inb, tb.y * 3 + 50, tb.y)
    y1 = ridge_crossfit_forecast(inp, F, tb2, period="train")
    _equal(y0[inb], y1[inb])
    assert not np.allclose(y0[~inb], y1[~inb])


def test_corr_c_validation_forecasts_use_the_full_fit(d, c_ctx):
    """crossfit changes only the training cases' feature: the stored coefficients (validation /
    test forecasts) are the full-period ridge either way, and an untrained model still predicts
    ridge_ar_l1."""
    from src.baselines.forecasting import PooledLADAR
    inp, F, tb = c_ctx
    b = S.forecast_batches(d, "val", origins=S.load_forecast_origins("val"))
    ref = PooledLADAR(alpha=1e-3).fit(inp, F, "train", train_batch=tb).predict(b, F)["y_hat"].to_numpy()
    ms = {cf: registry.get("mlp_corr", "C")(seed=0, hidden=8, crossfit=cf).prepare(inp, F, "train", train_batch=tb)
          for cf in (True, False)}
    assert ms[True].dims["ridge"] == ms[False].dims["ridge"]
    assert not np.array_equal(ms[True]._R[id(ms[True].data)], ms[False]._R[id(ms[False].data)])
    np.testing.assert_allclose(ms[True].predict(b, F)["y_hat"].to_numpy(), ref, atol=1e-3)


def test_run_labels_keep_old_runs_apart(tmp_path):
    """A relabelled run is listed and found as <name>@<label>, and no longer as <name>@<loss> or
    <name>; an unlabelled newer run takes those."""
    import json as _json
    for stamp, cfg in [("20260101-0000", {"hyperparameters": {"loss": "wape"}, "label": "insample"}),
                       ("20260102-0000", {"hyperparameters": {"loss": "wape"}})]:
        r = tmp_path / f"{stamp}_model_C_x"
        r.mkdir()
        (r / "config.json").write_text(_json.dumps(cfg))
    assert E.find_run("model_C_x@insample", tmp_path).name.startswith("20260101")
    assert E.find_run("model_C_x@wape", tmp_path).name.startswith("20260102")
    assert E.find_run("model_C_x", tmp_path).name.startswith("20260102")
    old = tmp_path / "20260101-0000_model_C_x"
    assert E._model_name(old, _json.loads((old / "config.json").read_text())) == "model_C_x@insample"


def test_route_uses_interpolation_below_tau_only():
    import importlib.util
    spec = importlib.util.spec_from_file_location("route_task_a", REPO_ROOT / "scripts" / "route_task_a.py")
    rt = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rt)
    bins = pd.date_range("2026-10-20 06:00", periods=4, freq="15min", tz="Asia/Karachi")
    ip = pd.DataFrame({"seed": 0, "approach_id": "a", "bin": bins, "y_hat": [1.0, 2.0, 3.0, 4.0]})
    gp = ip.assign(y_hat=[10.0, 20.0, 30.0, 40.0]).iloc[::-1]
    out = rt.route(ip, gp, np.array([15, 60, 75, 120]), 75)
    _equal(out["y_hat"].to_numpy(), [1.0, 2.0, 30.0, 40.0])


# ------------------------------------------------------------------ chunk 9
def _script(name):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_final_choice_by_validation_with_simplicity_ties():
    fm = _script("final_models")
    df = pd.DataFrame({"candidate": ["b", "l", "e", "r"], "kind": ["baseline", "learned", "ensemble", "combination"],
                       "val_score": [100.0, 90.0, 89.95, 95.0], "test_WAPE": [0.1, 0.3, 0.2, 0.05]})
    out = fm.choose(df.copy())
    assert out.loc[out["chosen"], "candidate"].item() == "l"          # 89.95 is within 0.1 % of 90: simpler wins
    df.loc[2, "val_score"] = 80.0
    assert fm.choose(df.copy()).loc[lambda x: x["chosen"], "candidate"].item() == "e"
    # the recorded validation total is per training seed (summed), Task A without training seeds: one total
    assert fm.n_seeds("A", {"train_seeds": [0, 1, 2]}) == 3 and fm.n_seeds("A", {"seeds": [0, 1, 2]}) == 1
    assert fm.n_seeds("C", {"seeds": [0, 1, 2]}) == 3


def test_stack_cross_window_validation_never_scores_on_its_fitting_window():
    """A member that is perfect on val2 only gets all the weight when val2 is in the fit; scored
    cross-window, a stack fitted on val1 cannot exploit it."""
    st = _script("stack_task_c")
    rng = np.random.default_rng(0)
    n = 300
    y = rng.gamma(3.0, 40.0, 2 * n)
    win = np.r_[["val"] * n, ["val2"] * n]
    good2 = np.where(win == "val2", y, y * 3)          # perfect on val2, bad on val1
    V = pd.DataFrame({"horizon": 1, "window": win, "y": y, "a": y * 1.2, "b": good2})
    sv = st.stack_validation(V, {"ab": ["a", "b"]}).set_index("stack")
    assert sv.loc["ab", "val_insample"] < sv.loc["ab", "val_cross_window"]
    assert sv.loc["member b", "val_cross_window"] == sv.loc["member b", "val_insample"]


# ------------------------------------------------------------------ chunk 10
def test_runner_custom_windows_fit_on_their_periods(d):
    """A Runner with other windows fits the tuning replicas on the tuning period and the final
    models on the final period (learning curve: the last n days), and never reads a bin after it."""
    R = Runner(d, "C", seeds=[0], fit_periods={"val": "tune_last14", "val2": "tune_last14", "test": "train_last14"})
    assert R.tune_period == "tune_last14" and R.final_period == "train_last14"
    cls = registry.get("mlp", "C")
    for period in (R.tune_period, R.final_period):
        m = R.replicas(cls, {"hidden": 8, "max_epochs": 1}, period)[0]
        b = pd.Series(m.data.sample_bins())
        lo, hi = S.periods()[period]
        assert b.min() >= lo - pd.Timedelta(days=7, hours=2) and b.max() < hi    # 7-day lag inputs reach back
    assert S.periods()["train_last14"][1] == S.periods()["train"][1]
    assert (S.periods()["train_last14"][1] - S.periods()["train_last14"][0]).days == 14
    assert S.periods()["val_roll2"][1] == S.periods()["val2"][0] == S.periods()["train_tune"][1]


def test_pinball_loss_and_level_interval_errors(d):
    import torch
    from src.data.features import build_features
    from src.models.intervals import loso_level_log_errors, pinball
    y = torch.tensor([0.0, 10.0])
    q = torch.tensor([[1.0, 1.0], [1.0, 1.0]])
    m = torch.tensor([True, True])
    # tau 0.1 / 0.9: y below q costs 0.9 / 0.1 per unit, above costs 0.1 / 0.9 per unit
    want = (0.9 * 1 + 0.1 * 1) + (0.1 * 9 + 0.9 * 9)       # summed over 2 rows x 2 quantiles
    assert abs(float(pinball(q, y, m)) - want / 2) < 1e-5
    f = S.load_folds()[0]
    inp = S.model_inputs(d, "B", fold=f.fold)
    F = build_features(inp, "train")
    e = loso_level_log_errors(inp, F, set(S.load_targets()))
    assert not set(e.index) & set(f.held_out) and np.isfinite(e).all() and len(e) >= 8


def test_ccf_finds_a_known_lag():
    import importlib.util
    spec = importlib.util.spec_from_file_location("city_lead_lag", REPO_ROOT / "scripts" / "city_lead_lag.py")
    ll = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ll)
    rng = np.random.default_rng(0)
    a = rng.normal(size=(5, 200))
    b = np.roll(a, 3, axis=1) + 0.3 * rng.normal(size=a.shape)
    c = ll.ccf(pd.DataFrame(a), pd.DataFrame(b), range(-5, 6))
    assert max(c, key=c.get) == 3 and c[3] > 0.9


def test_conformal_calibration_widens_to_the_finite_sample_quantile():
    import numpy as np
    import pandas as pd

    from src.models.intervals import calibrate, conformal_quantile, cqr_scores
    assert list(cqr_scores([5, 0, 12], [2, 2, 2], [10, 10, 10])) == [-3, 2, 2]
    s = np.arange(1, 10, dtype=float)                  # n = 9, alpha 0.2: ceil(10 * 0.8) = 8th smallest
    assert conformal_quantile(s, 0.2) == 8.0
    assert conformal_quantile([1.0], 0.2) == float("inf")
    rng = np.random.default_rng(0)
    y = rng.normal(100, 10, 4000)
    cal = pd.DataFrame({"y": y[:2000], "q10": 95.0, "q90": 105.0, "group": "g"})
    test = pd.DataFrame({"y": y[2000:], "q10": 95.0, "q90": 105.0, "group": "g"})
    out, corr = calibrate(cal, test, "group")
    assert corr["g"] > 0 and (out["q90"] - out["q10"] > 10).all()
    cov = ((out["y"] >= out["q10"]) & (out["y"] <= out["q90"])).mean()
    assert 0.77 < cov < 0.83
    narrow, c2 = calibrate(cal.assign(q10=50.0, q90=150.0), test.assign(q10=50.0, q90=150.0), "group")
    assert c2["g"] < 0 and (narrow["q10"] <= narrow["q90"]).all()   # too-wide intervals shrink


def test_capture_corrected_counts_and_scaled_bootstrap():
    import numpy as np
    import pandas as pd

    from src.capture import corrected_data, scaled_bootstrap
    c = pd.DataFrame({"approach_id": ["x", "x", "y"], "count": [10.0, 20.0, 30.0]})
    out = corrected_data({"counts_15min": c}, {"x": 0.5})
    assert out["counts_15min"]["count"].tolist() == [20.0, 40.0, 30.0] and c["count"].tolist() == [10.0, 20.0, 30.0]
    bins = pd.date_range("2026-10-18 08:00", periods=4, freq="1D", tz="Asia/Karachi")
    f = pd.DataFrame({"approach_id": ["x", "x", "y", "y"], "bin": bins, "y": [10.0, 10, 100, 100],
                      "abs_err": [1.0, 1, 10, 10], "group": "pooled"})
    g = f.assign(abs_err=[2.0, 2, 10, 10])
    t = scaled_bootstrap({(0, None): f}, {(0, None): g}, {"x": 1.0, "y": 1.0}, ["x"], n=50)
    assert np.isclose(t["WAPE_a"][0], 0.1) and np.isclose(t["WAPE_b"][0], 0.2)
    t2 = scaled_bootstrap({(0, None): f}, {(0, None): g}, {"x": 3.0}, ["x"], n=50)
    assert np.isclose(t2["WAPE_a"][0], 0.1) and np.isclose(t2["MAE_a"][0], 3.0)   # WAPE scale-free, MAE not
