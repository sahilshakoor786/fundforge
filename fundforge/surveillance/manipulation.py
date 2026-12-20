"""Manipulation / pump-and-dump surveillance.

Combines market evidence with media evidence, the way recent research does
(e.g. multimodal frameworks that fuse social volume, sentiment, coordination and
price/volume anomalies). Signals, each scaled 0..1:

  volume_spike     volume far above its own 60-day norm
  run_up           10-day rise that is extreme for this stock's volatility
  promo            headlines that read like stock promotion ("multibagger", "target 300%")
  coordination     the same story repeated across many outlets/channels
  silent_move      a huge move with no news at all
  circuit_streak   repeated upper-circuit closes (NSE price bands)
  post_dump        a run-up that has already collapsed (classic dump phase)
  illiquidity      amplifier: thin stocks are cheap to push around

The bot uses this only defensively: a flagged stock is banned from buying, and an
existing position in it is sold at the next rebalance.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

BANDS = (0.05, 0.10, 0.20)


def _sig(x: pd.DataFrame, centre: float, scale: float = 1.0) -> pd.DataFrame:
    return 1 / (1 + np.exp(-(x - centre) / scale))


def manipulation_scores(panel: dict[str, pd.DataFrame], news_feats: dict[str, pd.DataFrame] | None = None,
                        market: str = "") -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    c, h, v = panel["close"], panel["high"], panel["volume"]
    r1 = c.pct_change(fill_method=None)
    logv = np.log1p(v)
    med = logv.rolling(60, min_periods=40).median()
    mad = (logv - med).abs().rolling(60, min_periods=40).median() * 1.4826 + 1e-6
    vol_z = ((logv - med) / mad).rolling(5, min_periods=3).mean()
    sd = r1.rolling(60, min_periods=40).std().shift(10)          # vol measured BEFORE the move
    ret10 = c.pct_change(10, fill_method=None)
    run_z = ret10 / (sd * np.sqrt(10))
    turnover = (c * v).rolling(20, min_periods=15).mean()
    illiq = 1 - turnover.rank(axis=1, pct=True)

    comps: dict[str, pd.DataFrame] = {}
    comps["volume_spike"] = _sig(vol_z, 3.0, 0.7)
    comps["run_up"] = _sig(run_z, 3.5, 0.7)

    # circuit streak: close at day high with a move sitting right at a price band
    near_band = sum(((r1 - b).abs() < 0.0025).astype(float) for b in BANDS)
    at_high = ((h - c) / c).abs() < 0.001
    upper = (near_band > 0) & at_high
    comps["circuit_streak"] = (upper.astype(float).rolling(10, min_periods=1).sum() / 3).clip(0, 1)
    if market != "NSE":
        comps["circuit_streak"] = comps["circuit_streak"] * 0

    # post-dump: big run-up in the prior 30 days, now down hard from the peak
    peak20 = c.rolling(20, min_periods=10).max()
    prior_run = peak20 / c.shift(30).rolling(10, min_periods=5).min() - 1
    dd = c / peak20 - 1
    comps["post_dump"] = ((prior_run > 0.35) & (dd < -0.25)).astype(float).rolling(20, min_periods=1).max()

    if news_feats:
        idx, cols = c.index, c.columns
        promo = news_feats["promo"].reindex(index=idx, columns=cols).fillna(0)
        dup = news_feats["dup_ratio"].reindex(index=idx, columns=cols).fillna(0)
        n = news_feats["news_count"].reindex(index=idx, columns=cols).fillna(0)
        comps["promo"] = promo.clip(0, 1)
        comps["coordination"] = dup.where(n >= 4, 0)
        comps["silent_move"] = ((run_z > 4) & (n == 0)).astype(float)
    else:
        z = c * 0
        comps["promo"] = comps["coordination"] = comps["silent_move"] = z.fillna(0)

    weights = {"volume_spike": None, "run_up": None, "promo": 0.65, "coordination": 0.35,
               "silent_move": 0.35, "circuit_streak": 0.7, "post_dump": 0.6}
    pv = (comps["volume_spike"] * comps["run_up"]).fillna(0) * 0.85   # price AND volume together
    keep = 1 - pv
    for k, w in weights.items():
        if w is None:
            continue
        keep = keep * (1 - w * comps[k].fillna(0))
    core = 1 - keep
    score = (core * (0.55 + 0.45 * illiq.fillna(0.5))).clip(0, 1)
    comps["illiquidity"] = illiq
    return score, comps


def explain(comps: dict[str, pd.DataFrame], date, ticker: str, thresh: float = 0.4) -> str:
    parts = []
    for k, df in comps.items():
        try:
            val = float(df.at[date, ticker])
        except Exception:
            continue
        if k != "illiquidity" and val >= thresh:
            parts.append(f"{k}={val:.2f}")
    return ", ".join(parts)


def banned_set(score: pd.DataFrame, asof, threshold: float, cooloff_days: int) -> dict[str, float]:
    """Tickers whose score crossed the threshold within the last `cooloff_days` rows."""
    window = score.loc[:asof].tail(cooloff_days)
    mx = window.max()
    return {t: float(s) for t, s in mx.items() if pd.notna(s) and s >= threshold}
