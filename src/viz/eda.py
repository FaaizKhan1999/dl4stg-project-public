"""Exploratory analysis of the Multan Road pilot (one function per section).

Each function takes the dict from `src.data.load.load_pilot()` plus an `Out`
(where figures/tables go), writes its outputs, and returns a dict of key numbers.
Entry point: scripts/eda_pilot.py.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import BoundaryNorm, ListedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from src.data.load import REPO_ROOT, approach_site, haversine_m, wide_counts  # noqa: E402

# ---------------------------------------------------------------- style
# Reference categorical palette (dataviz skill), used in fixed order.
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df", "#fcfcfb"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 2, "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
    "legend.frameon": False, "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
})

# `reason` folded into five groups (README: ok/quiet are observed; the rest are missing).
REASON_GROUP = {
    "ok": "observed", "quiet": "observed (quiet)",
    "site_down": "missing: outage", "lanes_down": "missing: outage",
    "lanes_partial": "missing: outage", "approach_partial": "missing: outage",
    "dark_blind": "missing: dark", "dark_partial": "missing: dark",
    "not_in_service": "missing: not in service / instrumented",
    "not_instrumented": "missing: not in service / instrumented",
}
GROUP_ORDER = ["observed", "observed (quiet)", "missing: outage", "missing: dark",
               "missing: not in service / instrumented"]
GROUP_COLOR = ["#cde2fb", "#6da7ec", C[1], "#2b2b2a", "#c3c2b7"]
FLAGS = ["uncertain", "suspect_low", "low_volume", "low_light", "dark"]
BIN_MIN = 15
LONG_GAP_MIN = 75


@dataclass
class Out:
    fig_dir: Path = REPO_ROOT / "results" / "figures" / "eda"
    tab_dir: Path = REPO_ROOT / "results" / "tables" / "eda"
    interim_dir: Path = REPO_ROOT / "data" / "interim" / "pilot"

    def __post_init__(self):
        for p in (self.fig_dir, self.tab_dir):
            p.mkdir(parents=True, exist_ok=True)

    def fig(self, fig, name, pdf=False):
        fig.savefig(self.fig_dir / f"{name}.png")
        if pdf:
            fig.savefig(self.fig_dir / f"{name}.pdf")
        plt.close(fig)

    def table(self, df, name, index=True):
        df.to_csv(self.tab_dir / f"{name}.csv", index=index, float_format="%.4g")


# ---------------------------------------------------------------- helpers
def _counts(d):
    c = d["counts_15min"].copy()
    c["date"] = c["bin"].dt.tz_localize(None).dt.normalize()
    c["tod"] = c["bin"].dt.hour + c["bin"].dt.minute / 60
    c["slot"] = ((c["bin"].dt.hour - 6) * 4 + c["bin"].dt.minute // 15).astype(int)
    c["dow"] = c["bin"].dt.day_of_week
    c["daytype"] = np.select([c["dow"] == 6, c["dow"] == 5], ["Sunday", "Saturday"], "Mon–Fri")
    return c


def _eligible(d):
    a = d["approaches"]
    return sorted(a.loc[a["eligible_target"], "approach_id"])


def _tod_axis(ax):
    ax.set_xlim(6, 19)
    ax.set_xticks(range(6, 20, 2))
    ax.set_xticklabels([f"{h:02d}:00" for h in range(6, 20, 2)])


def camera_set_changes(c: pd.DataFrame) -> pd.DataFrame:
    """Days on which an approach's camera_set differs from the previous day."""
    daily = (c.groupby(["approach_id", "date"])["camera_set"].first().reset_index()
             .sort_values(["approach_id", "date"]))
    prev = daily.groupby("approach_id")["camera_set"].shift()
    ch = daily[prev.notna() & (daily["camera_set"] != prev)].copy()
    ch["from_set"] = prev[ch.index]
    return ch.rename(columns={"camera_set": "to_set"})


def missing_runs(c: pd.DataFrame, approaches=None) -> pd.DataFrame:
    """Runs of consecutive missing bins within a day (one row per run)."""
    if approaches is not None:
        c = c[c["approach_id"].isin(approaches)]
    c = c.sort_values(["approach_id", "bin"])
    new = (c["observed"] != c.groupby(["approach_id", "date"])["observed"].shift()) | \
          (c["slot"] == 0)
    run_id = new.cumsum()
    m = c.assign(run=run_id)[~c["observed"]]
    g = m.groupby("run")
    runs = pd.DataFrame({
        "approach_id": g["approach_id"].first(),
        "date": g["date"].first(),
        "start": g["bin"].first(),
        "start_slot": g["slot"].first(),
        "n_bins": g.size(),
        "reason": g["reason"].agg(lambda s: s.value_counts().index[0]),
    }).reset_index(drop=True)
    runs["length_min"] = runs["n_bins"] * BIN_MIN
    runs["reason_group"] = runs["reason"].map(REASON_GROUP)
    runs["touches_start"] = runs["start_slot"] == 0
    runs["touches_end"] = runs["start_slot"] + runs["n_bins"] == 52
    runs["whole_day"] = runs["n_bins"] == 52
    return runs


def long_share(runs: pd.DataFrame, min_len=LONG_GAP_MIN) -> float:
    return runs.loc[runs["length_min"] >= min_len, "n_bins"].sum() / runs["n_bins"].sum()


# ---------------------------------------------------------------- a. overview
def overview(d, out: Out) -> dict:
    c = _counts(d)
    a = d["approaches"].set_index("approach_id")
    ch = camera_set_changes(c).groupby("approach_id").size()
    obs = c[c["observed"]].groupby("approach_id")["count"]
    t = pd.DataFrame({
        "site_id": a["site_id"], "site_name": a["site_name"],
        "heading_deg": a["heading_deg"], "heading_verified": a["heading_verified"],
        "road_class": a["road_class"], "core_lane_cameras": a["core_lane_cameras"],
        "night_class": a["night_class"], "observed_share": a["observed_share"],
        "eligible_target": a["eligible_target"],
        "mean_count": obs.mean(), "median_count": obs.median(),
        "camera_set_changes": ch.reindex(a.index).fillna(0).astype(int),
    })
    t.index.name = "approach_id"
    # recompute observed_share to check approaches.parquet against counts_15min
    recomputed = c.groupby("approach_id")["observed"].mean()
    t["observed_share_recomputed"] = recomputed
    out.table(t, "a_overview_approaches")
    diff = (t["observed_share"] - recomputed).abs().max()
    mean_diff = (t["mean_count"] - a["mean_count_observed"]).abs().max()
    res = {
        "approaches": len(t), "sites": t["site_id"].nunique(),
        "eligible_approaches": int(t["eligible_target"].sum()),
        "eligible_sites": int(t.loc[t["eligible_target"], "site_id"].nunique()),
        "approaches_with_camera_set_change": int((t["camera_set_changes"] > 0).sum()),
        "max_abs_diff_observed_share_vs_recomputed": round(float(diff), 4),
        "max_abs_diff_mean_count_vs_parquet": round(float(mean_diff), 2),
    }
    print(t.drop(columns=["site_name"]).to_string(float_format="%.3g"))
    return res


# ---------------------------------------------------------------- b. missingness
def missingness(d, out: Out) -> dict:
    c = _counts(d)
    c["group"] = c["reason"].map(REASON_GROUP)
    gi = {g: i for i, g in enumerate(GROUP_ORDER)}
    ids = sorted(c["approach_id"].unique())
    dates = sorted(c["date"].unique())

    # heatmap: one row per approach, x = day × 52 slots
    img = np.full((len(ids), len(dates) * 52), np.nan)
    di = {dt: i for i, dt in enumerate(dates)}
    ai = {a: i for i, a in enumerate(ids)}
    img[c["approach_id"].map(ai), c["date"].map(di) * 52 + c["slot"]] = c["group"].map(gi)
    cmap = ListedColormap(GROUP_COLOR)
    fig, ax = plt.subplots(figsize=(16, 6.5))
    ax.imshow(img, aspect="auto", interpolation="nearest", cmap=cmap,
              norm=BoundaryNorm(np.arange(-0.5, len(GROUP_ORDER)), cmap.N))
    ax.grid(False)
    ax.set_yticks(range(len(ids)))
    elig = set(_eligible(d))
    ax.set_yticklabels([f"{a}{'' if a in elig else '  (not eligible)'}" for a in ids])
    wk = [i for i, dt in enumerate(dates) if pd.Timestamp(dt).day_of_week == 0]
    ax.set_xticks([i * 52 for i in wk])
    ax.set_xticklabels([pd.Timestamp(dates[i]).strftime("%a %d %b") for i in wk], rotation=0)
    for i in range(len(dates)):
        ax.axvline(i * 52 - 0.5, color=SURFACE, lw=0.3)
    for y in range(len(ids)):
        ax.axhline(y + 0.5, color=SURFACE, lw=1)
    ax.set_title("Bin status per approach, 6 Sep – 4 Nov 2026 (each day = 52 bins, 06:00–19:00)")
    ax.legend(handles=[Patch(color=col, label=g) for g, col in zip(GROUP_ORDER, GROUP_COLOR)],
              loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=5)
    out.fig(fig, "b_missingness_heatmap_approach_by_day")

    # share of each reason per approach
    share = pd.crosstab(c["approach_id"], c["reason"], normalize="index")
    out.table(share, "b_reason_share_by_approach")
    gshare = pd.crosstab(c["approach_id"], c["group"], normalize="index")[GROUP_ORDER]
    fig, ax = plt.subplots(figsize=(9, 6.5))
    left = np.zeros(len(gshare))
    for g, col in zip(GROUP_ORDER, GROUP_COLOR):
        ax.barh(gshare.index, gshare[g], left=left, color=col, label=g,
                edgecolor=SURFACE, linewidth=1)
        left += gshare[g].values
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("share of bins")
    ax.set_title("Share of bins by status, per approach")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.08), ncol=3)
    out.fig(fig, "b_reason_share_by_approach")

    # missing share by time of day (eligible approaches, and all)
    e = c[c["approach_id"].isin(elig)]
    tod = pd.DataFrame({
        "missing_share_eligible": 1 - e.groupby("tod")["observed"].mean(),
        "missing_share_all": 1 - c.groupby("tod")["observed"].mean(),
    })
    tg = pd.crosstab(e["tod"], e["group"], normalize="index")
    for g in GROUP_ORDER[2:]:
        tod[f"eligible_{g}"] = tg.get(g, 0)
    out.table(tod, "b_missing_share_by_time_of_day")
    fig, ax = plt.subplots(figsize=(9, 4))
    bottom = np.zeros(len(tg))
    for g, col in zip(GROUP_ORDER[2:], GROUP_COLOR[2:]):
        v = tg.get(g, pd.Series(0, index=tg.index)).values
        ax.bar(tg.index + 0.125, v, width=0.23, bottom=bottom, color=col, label=g,
               edgecolor=SURFACE, linewidth=0.5)
        bottom += v
    _tod_axis(ax)
    ax.set_ylim(0, 1)
    ax.set_ylabel("share of bins missing")
    ax.set_title("Missing share by time of day, eligible approaches (stacked by cause)")
    ax.legend(loc="upper left")
    out.fig(fig, "b_missing_share_by_time_of_day")

    res = {
        "missing_share_all": round(1 - c["observed"].mean(), 3),
        "missing_share_eligible": round(1 - e["observed"].mean(), 3),
        "eligible_missing_by_group": {g: round(float((e["group"] == g).mean()), 3)
                                      for g in GROUP_ORDER[2:]},
        "eligible_missing_share_06_08": round(1 - e.loc[e["tod"] < 8, "observed"].mean(), 3),
        "eligible_missing_share_17_19": round(1 - e.loc[e["tod"] >= 17, "observed"].mean(), 3),
    }
    return res


# ---------------------------------------------------------------- c. gaps
def gaps(d, out: Out) -> dict:
    c = _counts(d)
    runs = missing_runs(c, _eligible(d))
    out.interim_dir.mkdir(parents=True, exist_ok=True)
    runs.to_parquet(out.interim_dir / "gap_lengths.parquet", index=False)

    dist = (runs.groupby("length_min")
            .agg(runs=("n_bins", "size"), missing_bins=("n_bins", "sum")))
    dist["share_of_runs"] = dist["runs"] / dist["runs"].sum()
    dist["share_of_missing_bins"] = dist["missing_bins"] / dist["missing_bins"].sum()
    out.table(dist, "c_gap_length_distribution")
    by_group = runs.groupby("reason_group").agg(
        runs=("n_bins", "size"), missing_bins=("n_bins", "sum"),
        median_len_min=("length_min", "median"),
        share_ge_75min=("length_min", lambda s: (s >= LONG_GAP_MIN).mean()))
    out.table(by_group, "c_gap_runs_by_cause")

    # runs that are not structural (outage-type only), not full days, not touching the evening edge
    outage = runs[runs["reason_group"] == "missing: outage"]
    partial = runs[~runs["whole_day"]]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    bins = np.arange(0, 52 * 15 + 30, 15) - 7.5
    ax = axes[0]
    ax.hist(runs["length_min"], bins=bins, color=C[0], edgecolor=SURFACE, linewidth=0.5,
            weights=runs["n_bins"])
    ax.axvline(LONG_GAP_MIN - 7.5, color=INK2, lw=1, ls="--")
    ax.text(LONG_GAP_MIN, ax.get_ylim()[1] * 0.92, f" ≥ 75 min: {long_share(runs):.0%} of missing bins",
            color=INK2)
    ax.set_xlabel("run length (minutes)")
    ax.set_ylabel("missing bins in runs of this length")
    ax.set_title("Missing-run lengths, eligible approaches (weighted by bins)")
    ax = axes[1]
    for lab, r, col in [("all runs", runs, C[0]), ("outage runs only", outage, C[1]),
                        ("excluding whole-day runs", partial, C[2])]:
        # bin-weighted CDF: share of missing bins in runs of length <= x
        s = r.groupby("length_min")["n_bins"].sum().sort_index()
        ax.step(s.index, s.cumsum() / s.sum(), where="post", color=col, label=lab)
    ax.axvline(LONG_GAP_MIN, color=INK2, lw=1, ls="--")
    ax.set_xscale("log")
    ax.set_xticks([15, 30, 60, 120, 240, 480, 780])
    ax.set_xticklabels(["15", "30", "60", "120", "240", "480", "780"])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("run length (minutes, log)")
    ax.set_ylabel("share of missing bins in runs ≤ x")
    ax.set_title("Cumulative share of missing bins by run length")
    ax.legend(loc="upper left")
    out.fig(fig, "c_gap_run_length_histogram")

    res = {
        "eligible_missing_runs": len(runs),
        "share_missing_bins_in_runs_ge_75min": round(long_share(runs), 3),
        "share_ge_75min_excluding_whole_day_runs": round(long_share(partial), 3),
        "share_ge_75min_outage_runs_only": round(long_share(outage), 3),
        "whole_day_runs": int(runs["whole_day"].sum()),
        "median_run_min": float(runs["length_min"].median()),
        "median_outage_run_min": float(outage["length_min"].median()),
        "runs_touching_19h_end": int(runs["touches_end"].sum()),
    }
    return res


# ---------------------------------------------------------------- d. profiles
def profiles(d, out: Out) -> dict:
    c = _counts(d)
    o = c[c["observed"]]
    a = d["approaches"].set_index("approach_id")
    prof = o.groupby(["approach_id", "daytype", "tod"])["count"].mean().unstack("daytype")
    out.table(prof, "d_profile_by_time_of_day")
    ids = sorted(c["approach_id"].unique())
    fig, axes = plt.subplots(4, 6, figsize=(18, 10), sharex=True)
    for ax, aid in zip(axes.flat, ids):
        if aid in prof.index.get_level_values(0):
            p = prof.loc[aid]
            for k, col in zip(["Mon–Fri", "Saturday", "Sunday"], C):
                if k in p:
                    ax.plot(p.index, p[k], color=col, lw=1.5, label=k)
        ax.set_title(f"{aid}{'' if a.loc[aid, 'eligible_target'] else ' (not elig.)'}", fontsize=9)
        _tod_axis(ax)
        ax.set_xticks([6, 10, 14, 18])
        ax.set_xticklabels(["06", "10", "14", "18"])
        ax.set_ylim(bottom=0)
    for ax in axes.flat[len(ids):]:
        ax.set_visible(False)
    axes.flat[0].legend(loc="upper left", fontsize=8)
    fig.suptitle("Mean count per 15-min bin by time of day (observed bins only)", fontweight="bold")
    fig.tight_layout()
    out.fig(fig, "d_profiles_weekday_weekend_by_approach")

    # evening drop-off by month: count relative to the same approach's 14:00–16:00 mean
    elig = _eligible(d)
    e = o[o["approach_id"].isin(elig)].copy()
    e["month"] = e["bin"].dt.strftime("%b")
    ref = e[(e["tod"] >= 14) & (e["tod"] < 16)].groupby(["approach_id", "month"])["count"].mean()
    e = e.join(ref.rename("ref"), on=["approach_id", "month"])
    e["rel"] = e["count"] / e["ref"]
    e["night_ok"] = e["approach_id"].map(a["night_class"]).eq("night_ok")
    rel = e[e["tod"] >= 14].groupby(["night_ok", "month", "tod"])["rel"].median().unstack("month")
    out.table(rel, "d_evening_relative_profile_by_month")
    # first *evening* dark bin per day (`dark` is also True before sunrise in Oct/Nov)
    dark = c[c["dark"] & (c["tod"] >= 12)].groupby("date")["tod"].min()
    dark_on = dark.groupby(pd.to_datetime(dark.index).strftime("%b")).agg(["min", "max"])
    out.table(dark_on.rename(columns={"min": "earliest_dark_bin", "max": "latest_dark_bin"}),
              "d_dark_onset_by_month")
    months = ["Sep", "Oct", "Nov"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, ok in zip(axes, [True, False]):
        if ok not in rel.index.get_level_values(0):
            continue
        r = rel.loc[ok]
        for m, col in zip(months, C):
            if m in r:
                ax.plot(r.index, r[m], color=col, label=m, marker="o", ms=3)
                if m in dark_on.index:
                    ax.axvline(dark_on.loc[m, "max"], color=col, lw=1, ls=":")
        ax.set_xlim(14, 19)
        ax.set_xticks(range(14, 20))
        ax.set_xticklabels([f"{h}:00" for h in range(14, 20)])
        ax.axhline(1, color=MUTED, lw=1)
        ax.set_title(f"{'night_ok' if ok else 'other night classes'} approaches (eligible)")
        ax.set_xlabel("time of day (dotted: first dark bin, latest in month)")
    axes[0].set_ylabel("count / same approach's 14:00–16:00 mean (median)")
    axes[0].legend(loc="lower left")
    fig.suptitle("Evening drop-off by month", fontweight="bold")
    fig.tight_layout()
    out.fig(fig, "d_evening_dropoff_by_month")

    res = {"first_dark_bin_by_month": {m: f"{int(v)}:{int(round(v % 1 * 60)):02d}"
                                       for m, v in dark_on["min"].items()}}
    for ok in [True, False]:
        if ok in rel.index.get_level_values(0):
            r = rel.loc[ok]
            row = r.loc[r.index[r.index >= 18.0]].mean()
            res[f"rel_count_18-19h_{'night_ok' if ok else 'other'}"] = row.round(2).to_dict()
    return res


# ---------------------------------------------------------------- e. flags
def flags(d, out: Out) -> dict:
    c = _counts(d)
    o = c[c["observed"]]
    rate = o.groupby("approach_id")[FLAGS].mean()
    rate["dark_all_bins"] = c.groupby("approach_id")["dark"].mean()
    out.table(rate, "e_flag_rates_by_approach")
    tod = o.groupby("tod")[FLAGS].mean()
    out.table(tod, "e_flag_rates_by_time_of_day")
    elig = _eligible(d)
    oe = o[o["approach_id"].isin(elig)]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), gridspec_kw={"width_ratios": [1, 1.3]})
    ax = axes[0]
    im = ax.imshow(rate[FLAGS].values, aspect="auto", cmap=ListedColormap(
        ["#fcfcfb", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]),
        vmin=0, vmax=0.4)
    ax.grid(False)
    ax.set_xticks(range(len(FLAGS)))
    ax.set_xticklabels(FLAGS, rotation=30, ha="right")
    ax.set_yticks(range(len(rate)))
    ax.set_yticklabels(rate.index)
    for i in range(rate.shape[0]):
        for j, f in enumerate(FLAGS):
            v = rate.iloc[i][f]
            if v >= 0.005:
                ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=7,
                        color=INK if v < 0.25 else SURFACE)
    fig.colorbar(im, ax=ax, shrink=0.6, label="share of observed bins (capped at 40%)")
    ax.set_title("Flag rate per approach (observed bins)")
    ax = axes[1]
    for f, col in zip(FLAGS, C):
        ax.plot(tod.index + 0.125, tod[f], color=col, label=f)
    _tod_axis(ax)
    ax.set_ylim(0, 1)
    ax.set_ylabel("share of observed bins")
    ax.set_title("Flag rate by time of day (all approaches, observed bins)")
    ax.legend(loc="upper left")
    fig.tight_layout()
    out.fig(fig, "e_flag_rates")
    res = {f"{f}_rate_eligible_observed": round(float(oe[f].mean()), 3) for f in FLAGS}
    res["any_of_uncertain_suspect_low_low_light_eligible"] = round(
        float(oe[["uncertain", "suspect_low", "low_light"]].any(axis=1).mean()), 3)
    return res


# ---------------------------------------------------------------- f. camera sets
def camera_sets(d, out: Out) -> dict:
    c = _counts(d)
    o = c[c["observed"]]
    # mean per observed bin × 52 = a daily total that is not driven by how many bins are missing
    daily = o.groupby(["approach_id", "date"]).agg(mean=("count", "mean"), n=("count", "size"))
    daily["total_est"] = daily["mean"] * 52
    daily.loc[daily["n"] < 26, "total_est"] = np.nan  # under half the day observed
    ch = camera_set_changes(c)

    # level shift around each change: median daily estimate 7 days before vs after
    rows = []
    for _, r in ch.iterrows():
        s = daily.loc[r["approach_id"], "total_est"]
        before = s[(s.index < r["date"]) & (s.index >= r["date"] - pd.Timedelta(days=7))].median()
        after = s[(s.index >= r["date"]) & (s.index < r["date"] + pd.Timedelta(days=7))].median()
        n_from = len([x for x in str(r["from_set"]).split(";") if x])
        n_to = len([x for x in str(r["to_set"]).split(";") if x])
        rows.append({"approach_id": r["approach_id"], "date": r["date"].date(),
                     "cameras_before": n_from, "cameras_after": n_to,
                     "median_daily_before": before, "median_daily_after": after,
                     "ratio_after_before": after / before if before else np.nan,
                     "from_set": r["from_set"], "to_set": r["to_set"]})
    shifts = pd.DataFrame(rows)
    out.table(shifts, "f_camera_set_changes", index=False)

    ids = sorted(ch["approach_id"].unique())
    n = len(ids)
    ncol = 4
    fig, axes = plt.subplots(int(np.ceil(n / ncol)), ncol, figsize=(16, 2.6 * np.ceil(n / ncol)),
                             sharex=True)
    for ax, aid in zip(axes.flat, ids):
        s = daily.loc[aid, "total_est"]
        ax.plot(s.index, s.values, color=C[0], lw=1.5, marker="o", ms=2)
        if s.notna().sum() == 0:
            ax.text(0.5, 0.5, "no day with ≥ 26 observed bins", transform=ax.transAxes,
                    ha="center", va="center", color=MUTED)
            ax.set_yticks([])
        for _, r in ch[ch["approach_id"] == aid].iterrows():
            ax.axvline(r["date"], color=C[1], lw=1.2, ls="--")
        ax.set_title(aid, fontsize=9)
        ax.set_ylim(bottom=0)
        ax.tick_params(axis="x", labelrotation=30, labelsize=7)
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    fig.suptitle("Daily count (mean per observed bin × 52; days with ≥ 26 observed bins); "
                 "dashed = camera_set change", fontweight="bold")
    fig.tight_layout()
    out.fig(fig, "f_camera_set_changes_daily_totals")
    big = shifts[(shifts["ratio_after_before"] < 0.8) | (shifts["ratio_after_before"] > 1.25)]
    return {"camera_set_changes": len(shifts), "approaches_with_changes": n,
            "changes_with_level_shift_over_20pct": len(big),
            "largest_shifts": big.sort_values("ratio_after_before")[
                ["approach_id", "date", "cameras_before", "cameras_after", "ratio_after_before"]]
            .round(2).astype(str).values.tolist()}


# ---------------------------------------------------------------- g. map
def corridor_map(d, out: Out) -> dict:
    from shapely import wkt

    a = d["approaches"]
    sites = a.groupby("site_id")[["site_name", "lat", "lon"]].first()
    pad = 0.012
    lo_lat, hi_lat = sites["lat"].min() - pad, sites["lat"].max() + pad
    lo_lon, hi_lon = sites["lon"].min() - pad, sites["lon"].max() + pad
    rs = d["road_segments"]
    rs = rs[rs["highway"].isin(["motorway", "trunk", "primary", "secondary", "tertiary",
                                "motorway_link", "trunk_link", "primary_link",
                                "secondary_link", "residential", "unclassified"])]
    geoms = rs["geometry_wkt"].map(wkt.loads)
    b = np.array([g.bounds for g in geoms])  # minx(lon), miny(lat), maxx, maxy
    keep = (b[:, 2] >= lo_lon) & (b[:, 0] <= hi_lon) & (b[:, 3] >= lo_lat) & (b[:, 1] <= hi_lat)
    rs, geoms = rs[keep], geoms[keep]

    style = {  # class -> (color, width, z)
        "motorway": (C[6], 2.4, 5), "trunk": (C[7], 2.2, 5), "primary": (C[1], 1.8, 4),
        "secondary": (C[3], 1.3, 3), "tertiary": (C[2], 0.9, 2),
    }
    fig, ax = plt.subplots(figsize=(11, 11))
    ax.grid(False)
    for hw, g in zip(rs["highway"], geoms):
        base = hw.replace("_link", "")
        col, w, z = style.get(base, ("#d6d5d0", 0.4, 1))
        if hw.endswith("_link"):
            w *= 0.6
        xs, ys = g.xy
        ax.plot(xs, ys, color=col, lw=w, zorder=z, solid_capstyle="round")

    # movements between different sites, share >= 0.05
    mv = d["movements"].copy()
    mv["fs"] = approach_site(mv["from_approach"])
    mv["ts"] = approach_site(mv["to_approach"])
    m = mv[(mv["share_of_from"] >= 0.05) & (mv["fs"] != mv["ts"])]
    for _, r in m.iterrows():
        p, q = sites.loc[r["fs"]], sites.loc[r["ts"]]
        ax.annotate("", xy=(q["lon"], q["lat"]), xytext=(p["lon"], p["lat"]), zorder=7,
                    arrowprops=dict(arrowstyle="-|>", color=INK2, alpha=0.3,
                                    lw=0.3 + 5 * r["share_of_from"], mutation_scale=8,
                                    connectionstyle="arc3,rad=0.18", shrinkA=6, shrinkB=6))
    # sites + heading arrows (one per approach)
    ax.scatter(sites["lon"], sites["lat"], s=90, color=C[0], edgecolor=SURFACE, lw=2, zorder=9)
    L = 0.0045
    for _, r in a.iterrows():
        h = np.radians(r["heading_deg"])
        dx, dy = L * np.sin(h) / np.cos(np.radians(r["lat"])), L * np.cos(h)
        ax.annotate("", xy=(r["lon"] + dx, r["lat"] + dy), xytext=(r["lon"], r["lat"]), zorder=10,
                    arrowprops=dict(arrowstyle="-|>", color=C[0] if r["eligible_target"] else MUTED,
                                    lw=2.5, mutation_scale=14, shrinkA=4, shrinkB=0,
                                    path_effects=[matplotlib.patheffects.withStroke(
                                        linewidth=4.5, foreground=SURFACE)]))
    for sid, r in sites.iterrows():
        ax.annotate(f"{sid} {r['site_name']}", (r["lon"], r["lat"]), xytext=(8, -12),
                    textcoords="offset points", fontsize=8, color=INK, zorder=11,
                    bbox=dict(boxstyle="round,pad=0.2", fc=SURFACE, ec="none", alpha=0.85))
    ax.set_xlim(lo_lon, hi_lon)
    ax.set_ylim(lo_lat, hi_lat)
    ax.set_aspect(1 / np.cos(np.radians(sites["lat"].mean())))
    ax.set_xlabel("longitude")
    ax.set_ylabel("latitude")
    handles = [plt.Line2D([], [], color=v[0], lw=v[1], label=k) for k, v in style.items()]
    handles += [plt.Line2D([], [], color="#d6d5d0", lw=1, label="other roads"),
                plt.Line2D([], [], color=C[0], lw=2, label="approach heading (eligible)"),
                plt.Line2D([], [], color=MUTED, lw=2, label="approach heading (not eligible)"),
                plt.Line2D([], [], color=INK2, alpha=0.3, lw=0.3 + 5 * 0.3,
                           label="movement, share_of_from ≥ 0.05 (width ∝ share)")]
    ax.legend(handles=handles, loc="upper left", fontsize=8, frameon=True, facecolor=SURFACE,
              framealpha=0.92)
    ax.set_title("Multan Road pilot: sites, approach headings and movements")
    out.fig(fig, "g_map_sites_headings_movements", pdf=True)
    return {"segments_drawn": int(len(rs)), "movement_edges_drawn": int(len(m)),
            "same_site_movements_with_share_ge_0.05": int(
                ((mv["share_of_from"] >= 0.05) & (mv["fs"] == mv["ts"])).sum())}


# ---------------------------------------------------------------- h. correlation
def correlation(d, out: Out) -> dict:
    c = _counts(d)
    elig = _eligible(d)
    e = c[c["approach_id"].isin(elig)].copy()
    # residual after removing each approach's (daytype × time-of-day) mean profile
    prof = e[e["observed"]].groupby(["approach_id", "daytype", "slot"])["count"].transform("mean")
    e.loc[e["observed"], "resid"] = e.loc[e["observed"], "count"] - prof
    X, _ = wide_counts(e)
    R, _ = wide_counts(e, value="resid")
    corr = X.T.corr(min_periods=200)
    corr_r = R.T.corr(min_periods=200)
    n_both = (X.notna().astype(int) @ X.notna().astype(int).T)
    out.table(corr, "h_correlation_raw")
    out.table(corr_r, "h_correlation_residual")

    a = d["approaches"].set_index("approach_id")
    mv = d["movements"]
    linked = mv[mv["share_of_from"] >= 0.05]
    link = set(zip(linked["from_approach"], linked["to_approach"]))
    rows = []
    for i, p in enumerate(elig):
        for q in elig[i + 1:]:
            dist = haversine_m(a.loc[p, "lat"], a.loc[p, "lon"], a.loc[q, "lat"], a.loc[q, "lon"])
            rows.append({"a": p, "b": q, "distance_m": float(dist),
                         "same_site": a.loc[p, "site_id"] == a.loc[q, "site_id"],
                         "linked": (p, q) in link or (q, p) in link,
                         "n_both_observed": int(n_both.loc[p, q]),
                         "corr_raw": corr.loc[p, q], "corr_residual": corr_r.loc[p, q]})
    pairs = pd.DataFrame(rows)
    out.table(pairs, "h_pair_correlation_vs_distance", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(19, 6), gridspec_kw={"width_ratios": [1, 1, 1.1]})
    div = ListedColormap(["#184f95", "#3987e5", "#86b6ef", "#cde2fb", "#efeeea",
                          "#fbd4c4", "#f4a07e", "#eb6834", "#b8461b"])
    for ax, M, t in [(axes[0], corr, "raw counts"), (axes[1], corr_r, "residual after daily profile")]:
        im = ax.imshow(M.values, cmap=div, vmin=-1, vmax=1)
        ax.grid(False)
        ax.set_xticks(range(len(M)))
        ax.set_xticklabels(M.columns, rotation=90, fontsize=7)
        ax.set_yticks(range(len(M)))
        ax.set_yticklabels(M.index, fontsize=7)
        ax.set_title(f"Correlation, {t}")
    fig.colorbar(im, ax=axes[:2], shrink=0.7, label="Pearson r (pairwise observed bins)")
    ax = axes[2]
    for lab, mask, col, mk in [("same site", pairs["same_site"], C[2], "s"),
                               ("linked by movements (share ≥ 0.05)",
                                pairs["linked"] & ~pairs["same_site"], C[1], "o"),
                               ("other pairs", ~pairs["linked"] & ~pairs["same_site"], C[0], "o")]:
        p = pairs[mask]
        ax.scatter(p["distance_m"] / 1000, p["corr_residual"], s=36, color=col, marker=mk,
                   edgecolor=SURFACE, lw=1, label=lab, zorder=3)
    ax.axhline(0, color=MUTED, lw=1)
    ax.set_xlabel("distance between sites (km)")
    ax.set_ylabel("correlation of residuals")
    ax.set_title("Residual correlation vs distance (eligible approaches)")
    ax.legend(loc="upper right")
    out.fig(fig, "h_correlation_matrix_and_distance")

    diff = pairs[~pairs["same_site"]]
    rho = diff[["distance_m", "corr_residual"]].corr(method="spearman").iloc[0, 1]
    return {"eligible_pairs": len(pairs),
            "median_corr_raw": round(float(pairs["corr_raw"].median()), 2),
            "median_corr_residual": round(float(pairs["corr_residual"].median()), 2),
            "median_corr_residual_linked": round(float(diff.loc[diff["linked"], "corr_residual"].median()), 2),
            "median_corr_residual_unlinked": round(float(diff.loc[~diff["linked"], "corr_residual"].median()), 2),
            "spearman_distance_vs_residual_corr": round(float(rho), 2),
            "min_pair_overlap_bins": int(pairs["n_both_observed"].min())}


# ---------------------------------------------------------------- i. travel times
def travel_times(d, out: Out, n_pairs: int = 6) -> dict:
    tt = d["travel_times_15min"].copy()
    mv = d["movements"].copy()
    mv = mv[approach_site(mv["from_approach"]) != approach_site(mv["to_approach"])]
    top = mv.sort_values("vehicles", ascending=False).head(n_pairs)
    tt["tod"] = tt["bin"].dt.hour + tt["bin"].dt.minute / 60
    tt["weekend"] = tt["bin"].dt.day_of_week == 6
    rows = []
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.5), sharex=True)
    for ax, (_, r) in zip(axes.flat, top.iterrows()):
        t = tt[(tt["from_approach"] == r["from_approach"]) & (tt["to_approach"] == r["to_approach"])]
        t = t[~t["weekend"]]
        # vehicle-weighted typical median by departure time + spread across days
        g = t.groupby("tod").apply(lambda x: pd.Series({
            "median_s": np.average(x["median_s"], weights=x["vehicles"]),
            "q25": x["median_s"].quantile(0.25), "q75": x["median_s"].quantile(0.75),
            "vehicles": x["vehicles"].sum()}), include_groups=False)
        g = g[g["vehicles"] >= 20]
        ax.fill_between(g.index, g["q25"] / 60, g["q75"] / 60, color=C[0], alpha=0.2, lw=0,
                        label="IQR of daily medians")
        ax.plot(g.index, g["median_s"] / 60, color=C[0], label="vehicle-weighted median")
        ax.set_title(f"{r['from_approach']} → {r['to_approach']}  ({r['vehicles']:,} veh)", fontsize=9)
        _tod_axis(ax)
        ax.set_xticks([6, 9, 12, 15, 18])
        ax.set_xticklabels(["06", "09", "12", "15", "18"])
        ax.set_ylim(bottom=0)
        g2 = g.assign(pair=f"{r['from_approach']}->{r['to_approach']}")
        rows.append(g2.reset_index())
        if len(g):
            peak, base = g["median_s"].max(), g["median_s"].min()
            r_ = {"pair": f"{r['from_approach']}->{r['to_approach']}",
                  "min_median_s": base, "max_median_s": peak,
                  "peak_tod": g["median_s"].idxmax(), "ratio": peak / base}
            rows[-1].attrs.update(r_)
    for ax in axes[:, 0]:
        ax.set_ylabel("travel time (min)")
    axes.flat[0].legend(loc="upper left", fontsize=8)
    fig.suptitle("Travel time by departure time, top pairs between sites (Mon–Sat, bins with ≥ 20 vehicles)",
                 fontweight="bold")
    fig.tight_layout()
    out.fig(fig, "i_travel_time_by_time_of_day_top_pairs")
    allr = pd.concat(rows, ignore_index=True)
    out.table(allr, "i_travel_time_by_time_of_day_top_pairs", index=False)
    summ = pd.DataFrame([r.attrs for r in rows if r.attrs])
    out.table(summ, "i_travel_time_peak_vs_offpeak", index=False)
    return {"pairs": summ.assign(min_min=(summ["min_median_s"] / 60).round(1),
                                 max_min=(summ["max_median_s"] / 60).round(1),
                                 ratio=summ["ratio"].round(2))[
        ["pair", "min_min", "max_min", "peak_tod", "ratio"]].values.tolist()}


SECTIONS = {
    "overview": overview, "missingness": missingness, "gaps": gaps, "profiles": profiles,
    "flags": flags, "camera_sets": camera_sets, "map": corridor_map,
    "correlation": correlation, "travel_times": travel_times,
}
