"""Task B level regression: the LEVEL of a new site's approach from static installation facts.

Target: log of each target approach's training-period median count (Features.median of the
fold's inputs, so a held-out site, which has no visible count, is never a training row).
Features (level_features), only facts a planner knows before the camera produced any data:
    core_lane_cameras, road_lanes_osm (0 if not tagged) + missing flag, road class (one-hot),
    night class (one-hot), heading sin / cos
Nothing derived from counts, cameras in service, camera_set history, movements or travel times.

Candidates (simplest first): ridge with alpha 100, 10, 1 (features standardised on the training
rows), and a small random forest (300 trees, depth 3, at least 2 approaches per leaf).
Selection: leave-one-site-out over the training approaches, sites grouped as in the folds
(4712 and 4713 together), by the mean |log predicted - log true| per approach; ties within 0.1 %
go to the earlier (simpler) candidate. In a fold the selection uses only the fold's training
approaches (nested: the held-out site's median is never seen).

    lv = LevelRegression().fit(approaches, medians)      # medians: approach -> training median
    lv.predict(approaches, ["3729-EW", ...])             # counts (exp of the log prediction)

Volume-weighted variant (LevelRegression(weighted=True), fit(..., volumes=...)): same features,
candidates and leave-one-site-out set-up, but every training approach's error is weighted by its
training-period volume (training_volume: mean count per observed, non-dark, non-low-light bin of
the training period, i.e. per main-scored-like bin). Raw WAPE weights an
approach's level error by its volume, so this fit targets what raw WAPE measures; the unweighted
fit treats every approach alike, as WAPE_norm does. The volumes come from the fold's visible
training approaches only (the held-out site has no counts in the inputs).
    fit        weighted least squares (ridge) / weighted trees (forest) on the log level, sample
               weight = volume
    selection  leave-one-site-out, volume-weighted mean |predicted / true level - 1|: an
               approach's contribution to raw WAPE from a wrong level is about volume x |ratio - 1|
               (= the absolute level error); |log error| would let a low-volume approach be
               over-predicted many times over at almost no cost
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src import splits as S
from src.models.data import NIGHT_CLASSES, ROAD_CLASSES

# the ONLY columns of the approaches table the level regression reads
ALLOWED_COLUMNS = ("approach_id", "site_id", "core_lane_cameras", "road_lanes_osm", "road_class",
                   "night_class", "heading_deg")
CANDIDATES = (("ridge_a100", {"kind": "ridge", "alpha": 100.0}),
              ("ridge_a10", {"kind": "ridge", "alpha": 10.0}),
              ("ridge_a1", {"kind": "ridge", "alpha": 1.0}),
              ("forest", {"kind": "forest"}))
TIE_TOL = 1e-3


def level_features(approaches: pd.DataFrame) -> pd.DataFrame:
    """Static installation facts per approach (index approach_id)."""
    a = approaches[list(ALLOWED_COLUMNS)].set_index("approach_id")
    out = pd.DataFrame(index=a.index)
    out["core_lane_cameras"] = pd.to_numeric(a["core_lane_cameras"], errors="coerce").fillna(0.0)
    lanes = pd.to_numeric(a["road_lanes_osm"], errors="coerce")
    out["lanes"], out["lanes_missing"] = lanes.fillna(0.0), lanes.isna().astype(float)
    for c in ROAD_CLASSES:
        out[f"road_class_{c}"] = (a["road_class"] == c).astype(float)
    for c in NIGHT_CLASSES:
        out[f"night_class_{c}"] = (a["night_class"] == c).astype(float)
    h = np.radians(a["heading_deg"].astype(float))
    out["heading_sin"], out["heading_cos"] = np.sin(h), np.cos(h)
    return out.astype(float)


def site_groups(approaches: pd.DataFrame) -> pd.Series:
    """approach_id -> group for leave-one-site-out: the fold index of its site (4712 and 4713
    share a fold), or the site id for a site in no fold."""
    a = approaches[list(ALLOWED_COLUMNS)].set_index("approach_id")
    fold_of = {s: f.fold for f in S.load_folds() for s in f.sites}
    return a["site_id"].astype(int).map(lambda s: f"fold{fold_of[s]}" if s in fold_of else f"site{s}")


def make_model(spec: dict):
    if spec["kind"] == "ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=spec["alpha"]))
    if spec["kind"] == "forest":
        return RandomForestRegressor(n_estimators=300, max_depth=3, min_samples_leaf=2, random_state=0)
    raise ValueError(spec)


def fit_model(spec: dict, X, y, w=None):
    """make_model(spec) fitted on (X, y), with sample weights w if given (ridge: the scaler
    stays unweighted, the regression is weighted)."""
    m = make_model(spec)
    if w is None:
        return m.fit(X, y)
    w = np.asarray(w, float)
    kw = {"ridge__sample_weight": w} if spec["kind"] == "ridge" else {"sample_weight": w}
    return m.fit(X, y, **kw)


def loso_predictions(X: pd.DataFrame, y: pd.Series, groups: pd.Series, spec: dict, w=None) -> pd.Series:
    """log level per approach, each predicted by a model fitted without its group (site)."""
    pred = pd.Series(np.nan, index=X.index)
    w = None if w is None else pd.Series(np.asarray(w, float), index=X.index)
    for g in groups.unique():
        test = (groups == g).to_numpy()
        if test.all():
            continue
        m = fit_model(spec, X[~test], y[~test], None if w is None else w[~test])
        pred[test] = m.predict(X[test])
    return pred


def loso_errors(X: pd.DataFrame, y: pd.Series, groups: pd.Series, spec: dict, w=None) -> pd.Series:
    """|log predicted - log true| per approach (loso_predictions)."""
    return (loso_predictions(X, y, groups, spec, w) - y).abs()


def training_volume(inputs: dict, period: str = "train") -> pd.Series:
    """approach -> mean count per observed, non-dark, non-low-light bin of `period` (visible
    approaches only: a held-out approach has no observed count in its fold's inputs)."""
    c = inputs["counts"]
    c = c[S.in_period(c["bin"], period) & c["observed"].astype(bool) & ~c["dark"].astype(bool)
          & ~c["low_light"].astype(bool)]
    return c.groupby("approach_id")["count"].mean()


class LevelRegression:
    def __init__(self, weighted: bool = False):
        self.weighted = weighted

    def fit(self, approaches: pd.DataFrame, medians: pd.Series, targets=None, volumes=None):
        """medians: approach -> training median (visible approaches only); rows: target approaches
        (S.load_targets()) with a positive median (and, weighted, a positive volume).
        volumes (weighted only): approach -> training volume (training_volume)."""
        targets = set(S.load_targets() if targets is None else targets)
        med = medians[(medians > 0) & medians.index.isin(list(targets))].dropna()
        w = None
        if self.weighted:
            if volumes is None:
                raise ValueError("the volume-weighted level regression needs volumes")
            vol = volumes.reindex(med.index)
            med = med[(vol > 0).to_numpy()]
            w = vol.loc[med.index].to_numpy(float)
        F = level_features(approaches)
        X, y = F.loc[med.index], np.log(med.astype(float))
        groups = site_groups(approaches).loc[med.index]
        wn = None if w is None else w / w.sum()
        self.cv = {}
        for name, spec in CANDIDATES:
            if wn is None:                                  # mean |log error|
                self.cv[name] = float(loso_errors(X, y, groups, spec).mean())
            else:                                           # volume-weighted mean |ratio - 1|
                r = np.exp(loso_predictions(X, y, groups, spec, w) - y)
                self.cv[name] = float((np.abs(r.to_numpy() - 1) * wn).sum())
        best = min(self.cv.values())
        self.choice = next(n for n, _ in CANDIDATES if self.cv[n] <= best * (1 + TIE_TOL))
        self.model = fit_model(dict(CANDIDATES)[self.choice], X, y, w)
        self.train_ids = list(med.index)
        self.weights = None if w is None else dict(zip(med.index, w))
        return self

    def predict(self, approaches: pd.DataFrame, ids) -> np.ndarray:
        """Predicted level (count) per approach in `ids`."""
        X = level_features(approaches).loc[list(ids)]
        return np.exp(self.model.predict(X))
