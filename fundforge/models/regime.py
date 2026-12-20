"""Market regime filter: invest less when the market is falling and volatile.

Trend: benchmark above/below its 200-day average.
Volatility: 20-day realised vol above/below its own trailing 1-year median.
"""
from __future__ import annotations

import pandas as pd


def regime_exposure(bench_close: pd.Series, cfg: dict) -> tuple[pd.Series, pd.Series]:
    """Returns (exposure multiplier per date, regime label per date)."""
    if not cfg.get("enabled", True) or bench_close is None or bench_close.dropna().empty:
        idx = bench_close.index if bench_close is not None else pd.DatetimeIndex([])
        return pd.Series(1.0, index=idx), pd.Series("off", index=idx)
    ma = bench_close.rolling(cfg.get("trend_ma_days", 200), min_periods=100).mean()
    r = bench_close.pct_change(fill_method=None)
    vol = r.rolling(cfg.get("vol_lookback_days", 20), min_periods=10).std()
    vol_med = vol.rolling(252, min_periods=60).median()
    bull = bench_close >= ma
    calm = vol <= vol_med
    exp_cfg = cfg.get("exposure", {})
    label = pd.Series("bull_calm", index=bench_close.index)
    label[bull & ~calm] = "bull_volatile"
    label[~bull & calm] = "bear_calm"
    label[~bull & ~calm] = "bear_volatile"
    label[ma.isna() | vol_med.isna()] = "bull_calm"  # not enough history -> neutral
    # hysteresis: only switch regime after the new one persists `confirm_days`
    # (otherwise every wobble around the 200-day average resizes the whole book)
    k = int(cfg.get("confirm_days", 5))
    if k > 1 and len(label):
        vals, out, cur = label.to_numpy(), [], label.iloc[0]
        for i in range(len(vals)):
            window = vals[max(0, i - k + 1):i + 1]
            if len(window) == k and (window == window[-1]).all():
                cur = window[-1]
            out.append(cur)
        label = pd.Series(out, index=label.index)
    defaults = {"bull_calm": 1.0, "bull_volatile": 0.7, "bear_calm": 0.5, "bear_volatile": 0.25}
    expo = label.map(lambda k: float(exp_cfg.get(k, defaults[k])))
    return expo, label
