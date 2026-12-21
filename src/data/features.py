"""Feature builder (step 3). Input: the dict from splits.model_inputs(); output: a feature table
keyed by (approach_id, bin) plus training-period profiles.

    inp = model_inputs(data, "A", mask=m)
    F = build_features(inp, "train")
    F.table            # one row per approach x bin
    F.ha(ids, bins)    # historical average (approach x is_sunday x slot), NaN if no training data
    normalise(x, ids, F) / denormalise(z, ids, F)   # by the approach's training median

Nothing here reads data/pilot/final directly, so forbidden columns cannot appear.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from src.splits import in_period, periods

LAHORE = (31.52, 74.36)  # lat, lon
TZ = "Asia/Karachi"


# ------------------------------------------------------------------ sun
def sun_times(dates: list[date], lat: float | None = None, lon: float | None = None) -> pd.DataFrame:
    """Sunrise and sunset per date, via astral, as wall-clock times of the dataset's own time zone
    labelled PKT like its bins (src.dataset.SUN; the pilot: Lahore, PKT, unchanged)."""
    from astral import Observer
    from astral.sun import sunrise, sunset
    from zoneinfo import ZoneInfo
    from src import dataset as DS
    la, lo, local = DS.SUN
    lat, lon = (la if lat is None else lat), (lo if lon is None else lon)
    obs, tz = Observer(latitude=lat, longitude=lon), ZoneInfo(local)
    wall = lambda t: pd.Timestamp(t).tz_localize(None).tz_localize(TZ)  # noqa: E731
    rows = [{"date": pd.Timestamp(d), "sunrise": wall(sunrise(obs, d, tzinfo=tz)),
             "sunset": wall(sunset(obs, d, tzinfo=tz))} for d in dates]
    return pd.DataFrame(rows)


def dark_from_sun(bins: pd.Series, sun: pd.DataFrame) -> pd.Series:
    """Sun below the horizon during any part of the 15-min bin."""
    s = sun.set_index("date")
    d = bins.dt.tz_localize(None).dt.normalize()
    rise = d.map(s["sunrise"])
    set_ = d.map(s["sunset"])
    end = bins + pd.Timedelta(minutes=15)
    return (bins < rise) | (end > set_)


# ------------------------------------------------------------------ features object
@dataclass
class Features:
    table: pd.DataFrame          # index (approach_id, bin)
    profile: pd.Series           # index (approach_id, is_sunday, slot) -> mean count, training only
    median: pd.Series            # approach_id -> median observed count, training only
    train_period: tuple[pd.Timestamp, pd.Timestamp]
    dark_disagreement: float     # share of bins where sun-based dark != dark flag

    def ha(self, approach_ids, bins) -> np.ndarray:
        """Historical average for (approach, bin); NaN for approaches without training data."""
        bins = pd.Series(pd.to_datetime(bins))
        sl = ((bins.dt.hour - 6) * 4 + bins.dt.minute // 15).to_numpy()
        su = (bins.dt.day_of_week == 6).to_numpy()
        key = pd.MultiIndex.from_arrays([np.asarray(approach_ids), su, sl])
        return self.profile.reindex(key).to_numpy(float)

    def scale(self, approach_ids) -> np.ndarray:
        return self.median.reindex(np.asarray(approach_ids)).to_numpy(float)


def normalise(values, approach_ids, F: Features) -> np.ndarray:
    """count / the approach's training-period median (NaN if it has none)."""
    s = F.scale(approach_ids)
    return np.asarray(values, float) / np.where(s > 0, s, np.nan)


def denormalise(values, approach_ids, F: Features) -> np.ndarray:
    return np.asarray(values, float) * F.scale(approach_ids)


def _period(train_period) -> tuple[pd.Timestamp, pd.Timestamp]:
    return periods()[train_period] if isinstance(train_period, str) else tuple(train_period)


# ------------------------------------------------------------------ build
def build_features(inputs: dict, train_period="train") -> Features:
    lo, hi = _period(train_period)
    c = inputs["counts"].copy()
    a = inputs["approaches"].set_index("approach_id")

    t = c[["approach_id", "bin", "slot", "dow", "is_sunday", "dark", "low_light",
           "positions_in_service"]].copy()
    t["slot_sin"] = np.sin(2 * np.pi * t["slot"] / 52)
    t["slot_cos"] = np.cos(2 * np.pi * t["slot"] / 52)
    t["is_sunday"] = t["is_sunday"].astype(int)

    # light
    dates = sorted(c["date"].dt.date.unique())
    sun = sun_times(dates)
    s = sun.set_index("date")
    day = c["date"]
    t["minutes_to_sunset"] = ((day.map(s["sunset"]) - c["bin"]).dt.total_seconds() / 60).to_numpy()
    t["minutes_since_sunrise"] = ((c["bin"] - day.map(s["sunrise"])).dt.total_seconds() / 60).to_numpy()
    sun_dark = dark_from_sun(c["bin"], sun)
    disagree = float((sun_dark.to_numpy() != c["dark"].astype(bool).to_numpy()).mean())
    t["dark"] = t["dark"].astype(int)
    t["low_light"] = t["low_light"].astype(int)

    # cameras (camera_set is daily; NaN for held-out approaches in Task B)
    daily = c.groupby(["approach_id", "date"])["camera_set"].first().reset_index()
    prev = daily.groupby("approach_id")["camera_set"].shift()
    daily["changed"] = (prev.notna() & daily["camera_set"].notna() & (daily["camera_set"] != prev)).astype(int)
    daily["epoch_start"] = daily["date"].where(daily["changed"] == 1)
    first = daily.groupby("approach_id")["date"].transform("min")
    daily["epoch_start"] = daily.groupby("approach_id")["epoch_start"].ffill().fillna(first)
    daily["days_since_camera_set_change"] = (daily["date"] - daily["epoch_start"]).dt.days
    unknown = daily["camera_set"].isna()
    daily.loc[unknown, ["changed", "days_since_camera_set_change"]] = np.nan
    t = t.merge(daily[["approach_id", "date", "changed", "days_since_camera_set_change"]]
                .rename(columns={"changed": "camera_set_changed"}),
                left_on=["approach_id", c["date"]], right_on=["approach_id", "date"], how="left"
                ).drop(columns=["date", "key_1"], errors="ignore")

    # static
    st = pd.DataFrame(index=a.index)
    for col in ("road_class", "night_class"):
        st = st.join(pd.get_dummies(a[col], prefix=col, dtype=int))
    lanes = pd.to_numeric(a["road_lanes_osm"], errors="coerce")
    st["road_lanes_missing"] = lanes.isna().astype(int)
    st["road_lanes_osm"] = lanes.fillna(0.0)
    h = np.radians(a["heading_deg"].astype(float))
    st["heading_sin"], st["heading_cos"] = np.sin(h), np.cos(h)
    st["lat"], st["lon"] = a["lat"].astype(float), a["lon"].astype(float)
    t = t.join(st, on="approach_id")

    # profiles, training period only, from the (masked) inputs
    tr = c[(c["bin"] >= lo) & (c["bin"] < hi) & c["observed"]]
    prof = tr.groupby(["approach_id", "is_sunday", "slot"])["count"].mean()
    slot_mean = tr.groupby(["approach_id", "slot"])["count"].mean()
    full = pd.MultiIndex.from_product([sorted(c["approach_id"].unique()), [False, True], range(52)],
                                      names=["approach_id", "is_sunday", "slot"])
    prof = prof.reindex(full)
    fill = slot_mean.reindex(pd.MultiIndex.from_arrays(
        [full.get_level_values(0), full.get_level_values(2)])).to_numpy()
    prof = prof.fillna(pd.Series(fill, index=full))  # same approach, other day type
    # slots never observed in training (e.g. after dusk at night-blind cameras): nearest slot of
    # the same approach and day type (still training data only; all-NaN stays NaN)
    prof = prof.groupby(level=["approach_id", "is_sunday"], group_keys=False).apply(
        lambda s: s.ffill().bfill())
    med = tr.groupby("approach_id")["count"].median().reindex(sorted(c["approach_id"].unique()))

    F = Features(t.set_index(["approach_id", "bin"]).sort_index(), prof, med, (lo, hi), disagree)
    F.table["ha"] = F.ha(F.table.index.get_level_values(0), F.table.index.get_level_values(1))
    F.table["approach_median"] = F.scale(F.table.index.get_level_values(0))
    return F


FEATURE_COLUMNS_NUMERIC = [
    "slot", "slot_sin", "slot_cos", "dow", "is_sunday", "minutes_to_sunset",
    "minutes_since_sunrise", "dark", "low_light", "positions_in_service", "camera_set_changed",
    "days_since_camera_set_change", "road_lanes_osm", "road_lanes_missing", "heading_sin",
    "heading_cos", "lat", "lon",
]
