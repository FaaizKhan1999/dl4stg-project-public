"""Lead-lag between movement-linked approaches at 2 minutes (chunk 10), from the city report.

    python scripts/city_lead_lag.py --extract     # the only read of the workbook -> data/interim (not committed)
    python scripts/city_lead_lag.py               # analysis from data/interim/city/workbook_pilot_cameras.parquet

Source: data/raw/city/system_reports/vehicle_report_combined_2026-10-25_to_2026-10-31_anon.xlsx
(read only, never modified): Licensed Passing per camera and 2-minute slot, 25 - 31 Oct,
06:00 - 17:00 PKT. The pilot's approaches are matched to its cameras by EXACT site coordinates and
direction: an approach's lane cameras are the cameras at its site's coordinates whose Direction is
<direction_code>-P<k>-A<j> (lane cameras; B and overview O cameras are excluded). Licensed Passing
is summed over those cameras and over vehicle categories (pedestrians excluded) per 2-minute slot.
A slot with no row for any of the approach's cameras is missing (not zero); days split over two
sheets are concatenated and the duplicated boundary slot is summed once per camera row.

Analysis, every pair (from -> to) of the training-period movements with share_of_from >= 0.05
(the neighbour rule), both approaches matched:
  residual  2-minute count minus the approach's mean over the 7 days at that slot (its mean daily
            profile), missing slots left out
  ccf(k)    Pearson correlation of residual_from(t) and residual_to(t + k), k = -10 .. +10 slots
            (-20 .. +20 min), pairs within the same day only; positive k: `to` follows `from`
  peak      the lag with the largest correlation, against the movement's median travel time
            (training period, vehicle-weighted median of per-bin medians)
  15 min    the same with the 2-minute slots summed into 15-minute bins (slot start in the bin;
            7 or 8 slots per bin), lags -1, 0, +1 bins
Writes results/tables/lead_lag_pairs.csv, lead_lag_ccf.csv; figure
results/figures/final/lead_lag_1col.* (the 4 strongest cross-site pairs at 2 and 15 minutes).
"""
import argparse
import re
import sys
import time
import warnings
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import splits as S  # noqa: E402
from src.data.load import load_pilot  # noqa: E402

XLSX = REPO_ROOT / "data" / "raw" / "city" / "system_reports" / "vehicle_report_combined_2026-10-25_to_2026-10-31_anon.xlsx"
TAB = REPO_ROOT / "results" / "tables"
SLOTS = 330           # 06:00 - 17:00, 2 minutes
LAGS = range(-10, 11)
MIN_SHARE = 0.05


def lane_camera_map(approaches: pd.DataFrame) -> dict:
    """(lat, lon, Direction) -> approach_id for the pilot's lane cameras (pattern DIR-Pk-Aj)."""
    return {(float(r["lat"]), float(r["lon"]), r["direction_code"]): r["approach_id"] for _, r in approaches.iterrows()}


CAMERAS = REPO_ROOT / "data" / "interim" / "city" / "workbook_pilot_cameras.parquet"
COLS = ["Date", "Time (PKT)", "Camera ID", "Latitude", "Longitude", "Direction", "Category of Vehicle",
        "Licensed Passing"]


def extract():
    """The ONLY read of the workbook: every detail sheet, through pandas' calamine engine (fast, low
    memory; openpyxl read-only streaming as the fallback), one sheet at a time, keeping the columns
    above and the rows of the pilot's lane cameras (site coordinates exact, Direction DIR-Pk-Aj with
    DIR an approach of that site). -> data/interim/city/workbook_pilot_cameras.parquet."""
    d = load_pilot()
    amap = lane_camera_map(d["approaches"])
    coords = {(la, lo) for la, lo, _ in amap}
    pat = re.compile(r"^([A-Z]{2})-P\d+-A\d+$")

    def keep(df: pd.DataFrame) -> pd.DataFrame:
        df = df[[c for c in COLS]].copy()
        xy = list(zip(df["Latitude"].astype(float), df["Longitude"].astype(float)))
        df = df[[k in coords for k in xy]]
        m = df["Direction"].astype(str).str.extract(pat)[0]
        k = [(la, lo, dr) in amap for la, lo, dr in zip(df["Latitude"].astype(float), df["Longitude"].astype(float), m)]
        df = df[k].assign(approach_id=[amap[(la, lo, dr)] for la, lo, dr, ok in
                                       zip(df["Latitude"].astype(float), df["Longitude"].astype(float), m, k) if ok])
        return df

    t0 = time.time()
    parts = []
    try:
        xl = pd.ExcelFile(XLSX, engine="calamine")
        engine = "calamine"
        for sh in [x for x in xl.sheet_names if x.startswith("2026-")]:
            df = xl.parse(sh, usecols=COLS)
            parts.append(keep(df))
            print(f"{sh}: {len(df)} rows read, {len(parts[-1])} kept ({time.time() - t0:.0f}s)", flush=True)
            del df
    except Exception as e:                                   # fallback: openpyxl, streamed
        print(f"calamine failed ({e!r}); streaming with openpyxl", flush=True)
        import openpyxl
        engine, parts = "openpyxl", []
        wb = openpyxl.load_workbook(XLSX, read_only=True)
        for sh in [x for x in wb.sheetnames if x.startswith("2026-")]:
            it = wb[sh].iter_rows(values_only=True)
            head = list(next(it))
            buf = []
            for r in it:
                buf.append(r)
                if len(buf) >= 200_000:
                    parts.append(keep(pd.DataFrame(buf, columns=head)))
                    buf = []
            if buf:
                parts.append(keep(pd.DataFrame(buf, columns=head)))
            print(f"{sh} done ({time.time() - t0:.0f}s)", flush=True)
    out = pd.concat(parts, ignore_index=True)
    out["Date"] = out["Date"].astype(str).str[:10]
    out["Time (PKT)"] = out["Time (PKT)"].astype(str)
    out = out.rename(columns={"Date": "date", "Time (PKT)": "slot_label", "Camera ID": "camera", "Latitude": "lat",
                              "Longitude": "lon", "Direction": "direction", "Category of Vehicle": "category",
                              "Licensed Passing": "licensed"})
    CAMERAS.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(CAMERAS, index=False)
    print(f"wrote {CAMERAS} ({len(out)} rows, {out['approach_id'].nunique()} approaches, engine {engine}, "
          f"{time.time() - t0:.0f}s)")


def approach_series() -> pd.DataFrame:
    """2-minute Licensed Passing per approach from the extracted camera rows: pedestrians excluded,
    a camera-slot-category row duplicated across the two sheets of a split day kept once, summed
    over the approach's lane cameras and categories."""
    c = pd.read_parquet(CAMERAS)
    c = c[~c["category"].astype(str).str.lower().str.startswith("pedestr")]
    c = c.drop_duplicates(["approach_id", "camera", "date", "slot_label", "category"])
    g = c.groupby(["approach_id", "date", "slot_label"], as_index=False)["licensed"].sum()
    g["slot"] = g["slot_label"].map(lambda s_: (int(s_[:2]) * 60 + int(s_[3:5]) - 360) // 2)
    return g[(g["slot"] >= 0) & (g["slot"] < SLOTS)]


def residuals(series: pd.DataFrame, slots: int) -> pd.DataFrame:
    """[approach] -> DataFrame (date x slot) of count minus the 7-day mean at that slot."""
    out = {}
    for a, g in series.groupby("approach_id"):
        X = g.pivot(index="date", columns="slot", values="licensed").reindex(columns=range(slots))
        out[a] = X - X.mean(axis=0)
    return out


def ccf(ra: pd.DataFrame, rb: pd.DataFrame, lags) -> dict:
    days = sorted(set(ra.index) & set(rb.index))
    A, B = ra.loc[days].to_numpy(float), rb.loc[days].to_numpy(float)
    T = A.shape[1]
    out = {}
    for k in lags:
        if k >= 0:
            x, y = A[:, :T - k], B[:, k:]
        else:
            x, y = A[:, -k:], B[:, :T + k]
        ok = np.isfinite(x) & np.isfinite(y)
        out[k] = float(np.corrcoef(x[ok], y[ok])[0, 1]) if ok.sum() > 30 else np.nan
    return out


def analyse():
    from src.viz.final_figs import lead_lag_fig
    d = load_pilot()
    a = d["approaches"].set_index("approach_id")
    s2 = approach_series()
    s2 = s2[s2["licensed"] > 0]
    # 15-minute version: 2-minute slots summed by the 15-minute bin of their start
    s15 = s2.assign(slot=(s2["slot"] * 2) // 15).groupby(["approach_id", "date", "slot"], as_index=False)["licensed"].sum()
    R2, R15 = residuals(s2, SLOTS), residuals(s15, 44)
    mv, _ = S.train_movements(d)
    mv = mv[mv["share_of_from"] >= MIN_SHARE]
    rows, curves = [], []
    for _, m in mv.iterrows():
        f, t = m["from_approach"], m["to_approach"]
        if f not in R2 or t not in R2 or f == t:
            continue
        c2, c15 = ccf(R2[f], R2[t], LAGS), ccf(R15[f], R15[t], range(-1, 2))
        k2 = max(c2, key=lambda k: -np.inf if np.isnan(c2[k]) else c2[k])
        k15 = max(c15, key=lambda k: -np.inf if np.isnan(c15[k]) else c15[k])
        rows.append({"from": f, "to": t, "same_site": a.loc[f, "site_id"] == a.loc[t, "site_id"],
                     "share_of_from": m["share_of_from"], "vehicles_train": m["vehicles"],
                     "median_travel_min": m["median_travel_s"] / 60,
                     "peak_lag_min_2min": 2 * k2, "peak_corr_2min": c2[k2], "corr_lag0_2min": c2[0],
                     "peak_lag_min_15min": 15 * k15, "peak_corr_15min": c15[k15], "corr_lag0_15min": c15[0]})
        curves += [{"from": f, "to": t, "resolution": "2 min", "lag_min": 2 * k, "corr": v} for k, v in c2.items()]
        curves += [{"from": f, "to": t, "resolution": "15 min", "lag_min": 15 * k, "corr": v} for k, v in c15.items()]
    P = pd.DataFrame(rows).sort_values("peak_corr_2min", ascending=False)
    P.to_csv(TAB / "lead_lag_pairs.csv", index=False, float_format="%.4g")
    pd.DataFrame(curves).to_csv(TAB / "lead_lag_ccf.csv", index=False, float_format="%.4g")
    pd.set_option("display.width", 220)
    print(P.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    x = P[~P["same_site"]]
    print(f"\ncross-site pairs: {len(x)}; median peak corr 2 min {x['peak_corr_2min'].median():.3f}, "
          f"15 min {x['peak_corr_15min'].median():.3f}; Spearman(peak lag, travel time) "
          f"{x[['peak_lag_min_2min', 'median_travel_min']].corr(method='spearman').iloc[0, 1]:.2f}")
    print(lead_lag_fig())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extract", action="store_true")
    args = ap.parse_args()
    warnings.simplefilter("ignore")
    extract() if args.extract else analyse()


if __name__ == "__main__":
    main()
