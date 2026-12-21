"""Cross-sectional ML ranker with walk-forward training.

The model does not try to predict prices. It ranks stocks *against each other*
for the next `horizon` days (the approach Qlib popularised with LightGBM on
Alpha158). Ranking is far more robust than price prediction because market-wide
moves cancel out.

Leakage defences:
  * labels at date d need prices up to d+horizon, so a model used on date t is
    trained only on rows with date <= t - horizon  (purge gap)
  * training uses a rolling window, retrained every `retrain_every_days`
  * every prediction in a walk-forward run is strictly out-of-sample
"""
from __future__ import annotations

import logging
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


def make_labels(close: pd.DataFrame, horizon: int) -> tuple[pd.Series, pd.Series]:
    """Returns (rank_label, raw_excess_return) as long Series indexed (date, ticker)."""
    fwd = close.shift(-horizon) / close - 1
    excess = fwd.sub(fwd.median(axis=1), axis=0)
    rank = fwd.rank(axis=1, pct=True) - 0.5
    rl, ex = rank.stack(future_stack=True), excess.stack(future_stack=True)
    rl.index.names = ex.index.names = ["date", "ticker"]
    return rl, ex


class CrossSectionalRanker:
    def __init__(self, model_cfg: dict | None = None, horizon: int = 5):
        self.cfg = model_cfg or {}
        self.horizon = horizon
        self.model = None
        self.features: list[str] = []
        self.trained_until = None

    def _new_model(self):
        c = self.cfg
        try:
            from lightgbm import LGBMRegressor

            return LGBMRegressor(
                n_estimators=c.get("n_estimators", 300), learning_rate=c.get("learning_rate", 0.03),
                num_leaves=c.get("num_leaves", 15), min_child_samples=c.get("min_child_samples", 50),
                subsample=c.get("subsample", 0.8), subsample_freq=1,
                colsample_bytree=c.get("colsample", 0.8), reg_lambda=1.0, verbose=-1, n_jobs=2,
                random_state=int(c.get("seed", 0)),     # same data -> same model (tests repeatable)
            )
        except ImportError:
            from sklearn.ensemble import HistGradientBoostingRegressor

            return HistGradientBoostingRegressor(
                max_iter=c.get("n_estimators", 300), learning_rate=c.get("learning_rate", 0.03),
                max_leaf_nodes=c.get("num_leaves", 15), min_samples_leaf=c.get("min_child_samples", 50),
                random_state=int(c.get("seed", 0)),
            )

    # ------------------------------------------------------------------
    def _train_slice(self, X: pd.DataFrame, y: pd.Series, asof: pd.Timestamp,
                     dates: pd.DatetimeIndex) -> tuple[pd.DataFrame, pd.Series] | None:
        pos = dates.searchsorted(asof, side="right") - 1
        end_pos = pos - self.horizon                      # purge: labels must be fully realised
        if end_pos < 50:
            return None
        start_pos = max(0, end_pos - int(self.cfg.get("train_window_days", 750)))
        lo, hi = dates[start_pos], dates[end_pos]
        d = X.index.get_level_values(0)
        mask = (d >= lo) & (d <= hi)
        Xs, ys = X[mask], y.reindex(X.index[mask])
        ok = ys.notna() & Xs.notna().sum(axis=1).gt(len(Xs.columns) * 0.6)
        Xs, ys = Xs[ok], ys[ok]
        if len(ys) < int(self.cfg.get("min_train_rows", 2000)):
            return None
        return Xs, ys

    def fit_asof(self, X: pd.DataFrame, y: pd.Series, asof) -> bool:
        dates = pd.DatetimeIndex(sorted(X.index.get_level_values(0).unique()))
        sl = self._train_slice(X, y, pd.Timestamp(asof), dates)
        if sl is None:
            return False
        Xs, ys = sl
        self.features = list(X.columns)
        self.model = self._new_model()
        self.model.fit(Xs.values, ys.values)
        self.trained_until = Xs.index.get_level_values(0).max()
        return True

    def predict(self, X: pd.DataFrame) -> pd.Series:
        if self.model is None:
            raise RuntimeError("model not trained")
        Xv = X.reindex(columns=self.features)
        p = self.model.predict(Xv.values)
        return pd.Series(p, index=X.index)

    def walk_forward(self, X: pd.DataFrame, y: pd.Series, start=None,
                     retrain_every: int | None = None) -> pd.Series:
        """Out-of-sample predictions for every date from `start`, retraining periodically."""
        retrain_every = retrain_every or int(self.cfg.get("retrain_every_days", 20))
        dates = pd.DatetimeIndex(sorted(X.index.get_level_values(0).unique()))
        start = pd.Timestamp(start) if start is not None else dates[min(len(dates) - 1, 300)]
        test_dates = dates[dates >= start]
        preds = []
        last_fit = None
        d_lvl = X.index.get_level_values(0)
        for i, d in enumerate(test_dates):
            if last_fit is None or (dates.get_loc(d) - dates.get_loc(last_fit)) >= retrain_every:
                if self.fit_asof(X, y, d):
                    last_fit = d
            if self.model is None:
                continue
            Xd = X[d_lvl == d]
            if len(Xd):
                preds.append(self.predict(Xd))
        if not preds:
            return pd.Series(dtype=float)
        return pd.concat(preds)

    # ------------------------------------------------------------------
    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as fh:
            pickle.dump({"model": self.model, "features": self.features, "cfg": self.cfg,
                         "horizon": self.horizon, "trained_until": self.trained_until}, fh)

    @classmethod
    def load(cls, path: str | Path) -> "CrossSectionalRanker":
        with open(path, "rb") as fh:
            d = pickle.load(fh)
        m = cls(d["cfg"], d["horizon"])
        m.model, m.features, m.trained_until = d["model"], d["features"], d["trained_until"]
        return m


def information_coefficient(pred: pd.Series, realized: pd.Series) -> pd.Series:
    """Daily Spearman rank correlation between predictions and realised returns."""
    df = pd.DataFrame({"p": pred, "r": realized.reindex(pred.index)}).dropna()
    if df.empty:
        return pd.Series(dtype=float)
    return df.groupby(level=0).apply(lambda g: g["p"].rank().corr(g["r"].rank()) if len(g) > 5 else np.nan).dropna()
