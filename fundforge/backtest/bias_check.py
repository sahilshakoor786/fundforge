"""`lookahead-check`: does any input the bot uses peek at the future?

Idea taken from freqtrade's `lookahead-analysis`: compute everything once on the full
history, then again with the data CUT OFF at a past date, and compare the values for that
date. A value that changes when later days are removed was using later days = look-ahead
bias, and a backtest built on it looks better than real trading can be.

Checked: every model input (price/volume factors, cross-sectional ranks), the market-trend
brake, the manipulation score and the liquidity filter. (Labels look ahead on purpose; the
model only learns from labels that were complete before the day it trades.)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..config import Config
from ..features.sentiment import daily_news_features
from ..features.technical import compute_features, stack_features
from ..models.regime import regime_exposure
from ..pipeline import Pipeline
from ..surveillance.manipulation import manipulation_scores

VERSION = "lookahead-check v1"


def _inputs(panel: dict, bench: pd.Series, cfg: Config, m: str) -> dict:
    """Everything the bot decides from, for the given data (nothing from the store)."""
    dates, tickers = panel["close"].index, list(panel["close"].columns)
    feats = compute_features(panel)
    news = daily_news_features(pd.DataFrame(), dates, tickers)
    manip, _ = manipulation_scores(panel, news, m)
    expo, _ = regime_exposure(bench, cfg.get("strategy.regime", {}) or {})
    mc = cfg.market(m)
    turnover = (panel["close"] * panel["volume"]).rolling(20, min_periods=15).mean()
    elig = ((turnover >= float(mc.get("min_avg_turnover", 0))) &
            (panel["close"] >= float(mc.get("min_price", 0)))).astype(float)
    return {"X": stack_features(feats, rank=True), "manip": manip, "expo": expo, "elig": elig}


def check_market(cfg: Config, m: str, n_dates: int = 12, tol: float = 1e-6,
                 pipe: Pipeline | None = None) -> dict:
    pipe = pipe or Pipeline(cfg)
    _, panel, bench, _ = pipe.load_prices(m)
    for k in ("open", "high", "low", "close"):
        panel[k] = panel[k].ffill(limit=3)
    panel["volume"] = panel["volume"].fillna(0)
    full = _inputs(panel, bench, cfg, m)
    dates = panel["close"].index
    if len(dates) < 330:
        return {"market": m, "error": "not enough history"}
    sample = dates[np.linspace(300, len(dates) - 25, n_dates).astype(int)]
    biased: dict[str, int] = {}
    checked = 0
    for d in sample:
        cut = {k: v.loc[:d] for k, v in panel.items()}
        part = _inputs(cut, bench.loc[:d], cfg, m)
        # model inputs
        a = full["X"].xs(d, level=0)
        b = part["X"].xs(d, level=0).reindex(a.index)
        for col in a.columns:
            x, y = a[col].astype(float), b[col].astype(float)
            both = x.notna() & y.notna()
            if (x.notna() != y.notna()).any() or (both.any() and (x[both] - y[both]).abs().max() > tol):
                biased[col] = biased.get(col, 0) + 1
        # other inputs
        for name in ("manip", "elig"):
            x, y = full[name].loc[d].astype(float), part[name].loc[d].reindex(full[name].columns).astype(float)
            both = x.notna() & y.notna()
            if both.any() and (x[both] - y[both]).abs().max() > tol:
                biased[name] = biased.get(name, 0) + 1
        if abs(float(full["expo"].loc[d]) - float(part["expo"].loc[d])) > tol:
            biased["market_trend_brake"] = biased.get("market_trend_brake", 0) + 1
        checked += 1
    return {"market": m, "dates": checked, "inputs": int(full["X"].shape[1]) + 3, "biased": biased}


def cmd_lookahead_check(cfg: Config, args) -> None:
    L = [f"=== {VERSION} ===",
         "Every input is computed on the full history and again with the data cut off at a past date;",
         "an input whose value for that date changes was using later days (look-ahead bias).",
         "Idea from freqtrade's lookahead-analysis.", ""]
    bad = False
    for m in cfg.enabled_markets():
        r = check_market(cfg, m, n_dates=int(getattr(args, "dates", 12)))
        if "error" in r:
            L.append(f"{m}: {r['error']}")
            continue
        if r["biased"]:
            bad = True
            L.append(f"{m}: LOOK-AHEAD FOUND in {len(r['biased'])} of {r['inputs']} inputs "
                     f"(checked {r['dates']} dates): " +
                     ", ".join(f"{k} ({v} dates)" for k, v in sorted(r["biased"].items())))
        else:
            L.append(f"{m}: clean - none of {r['inputs']} inputs changed when the future was removed "
                     f"(checked {r['dates']} dates)")
    L.append("")
    L.append("VERDICT: " + ("FIX NEEDED - backtest results that use these inputs are too optimistic"
                            if bad else "PASS - no look-ahead in the inputs"))
    txt = "\n".join(L) + "\n"
    Path(args.out).write_text(txt)
    print(txt)
