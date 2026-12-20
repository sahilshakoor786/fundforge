"""Price/volume factor library (a compact cousin of Qlib's Alpha158).

Every feature at date t uses ONLY data up to and including t's close.
tests/test_no_lookahead.py enforces this.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _rsi(close: pd.DataFrame, n: int = 14) -> pd.DataFrame:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    rs = up / dn.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def compute_features(panel: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """panel: field -> DataFrame(date x ticker). Returns feature -> DataFrame(date x ticker)."""
    c, h, lo, v = panel["close"], panel["high"], panel["low"], panel["volume"]
    o = panel["open"]
    r1 = c.pct_change(fill_method=None)
    logv = np.log1p(v)
    turnover = c * v
    f: dict[str, pd.DataFrame] = {}
    # momentum / reversal at several horizons
    for n in (1, 5, 10, 20, 60, 120):
        f[f"ret_{n}"] = c.pct_change(n, fill_method=None)
    f["mom_12_1"] = c.shift(21) / c.shift(252) - 1          # classic 12-1 month momentum
    # trend
    for n in (5, 20, 60, 200):
        f[f"ma_ratio_{n}"] = c / c.rolling(n, min_periods=int(n * 0.8)).mean() - 1
    # risk
    f["vol_20"] = r1.rolling(20, min_periods=15).std()
    f["vol_60"] = r1.rolling(60, min_periods=45).std()
    f["downvol_20"] = r1.clip(upper=0).rolling(20, min_periods=15).std()
    f["vol_ratio"] = f["vol_20"] / f["vol_60"]
    f["maxdd_60"] = c / c.rolling(60, min_periods=45).max() - 1
    f["dist_52w_high"] = c / c.rolling(252, min_periods=200).max() - 1
    f["skew_60"] = r1.rolling(60, min_periods=45).skew()
    # oscillators / range
    f["rsi_14"] = _rsi(c, 14) / 100.0
    hh, ll = h.rolling(20, min_periods=15).max(), lo.rolling(20, min_periods=15).min()
    f["stoch_20"] = (c - ll) / (hh - ll).replace(0, np.nan)
    f["range_20"] = ((h - lo) / c).rolling(20, min_periods=15).mean()
    f["gap_5"] = (o / c.shift(1) - 1).rolling(5, min_periods=4).mean()
    # volume / liquidity
    f["vol_surge_5"] = logv.rolling(5, min_periods=4).mean() - logv.rolling(60, min_periods=45).mean()
    f["log_turnover_20"] = np.log1p(turnover.rolling(20, min_periods=15).mean())
    f["amihud_20"] = (r1.abs() / turnover.replace(0, np.nan)).rolling(20, min_periods=15).mean() * 1e9
    f["corr_pv_20"] = r1.rolling(20, min_periods=15).corr(logv.diff())
    return f


def cs_rank(df: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional percentile rank per date, centred on 0 (range -0.5..0.5)."""
    return df.rank(axis=1, pct=True) - 0.5


def stack_features(feats: dict[str, pd.DataFrame], rank: bool = True) -> pd.DataFrame:
    """feature dict -> long DataFrame indexed by (date, ticker)."""
    cols = {}
    for name, df in feats.items():
        x = cs_rank(df) if rank else df
        cols[name] = x.stack(future_stack=True)
    out = pd.DataFrame(cols)
    out.index.names = ["date", "ticker"]
    return out
