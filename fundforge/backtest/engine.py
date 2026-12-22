"""Walk-forward backtester.

Timeline per rebalance (no look-ahead):
  day d close  -> features/scores known -> targets computed
  day d+1 open -> orders executed at the open price, with costs + slippage
  every close  -> portfolio marked to market
The same drawdown kill switch as live trading is simulated (go to cash, then
wait `kill_cooloff_days` before re-entering).
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..config import Config
from ..models.ranker import CrossSectionalRanker, information_coefficient
from ..pipeline import MarketState, compute_targets, market_param
from ..strategy.portfolio import affordable
from .metrics import perf_stats

log = logging.getLogger(__name__)


@dataclass
class BacktestResult:
    market: str
    equity: pd.Series
    benchmark: pd.Series
    equal_weight: pd.Series
    trades: pd.DataFrame
    stats: dict
    bench_stats: dict
    ew_stats: dict
    ic: pd.Series
    exposure: pd.Series
    banned_log: list


def run_backtest(state: MarketState, cfg: Config, preds: pd.Series | None = None,
                 n_trials: int = 1, kill_cooloff_days: int = 20, progress: bool = False) -> BacktestResult:
    from ..pipeline import strategy_cfg
    mc = cfg.market(state.market)
    s = strategy_cfg(cfg, state.market)
    risk = cfg.get("risk", {})
    horizon = int(s.get("horizon_days", 5))
    if preds is None:
        ranker = CrossSectionalRanker(s.get("model", {}), horizon)
        preds = ranker.walk_forward(state.X, state.y_rank)
    if preds.empty:
        raise RuntimeError("No out-of-sample predictions (not enough history for training?)")
    ic = information_coefficient(preds, state.y_excess)
    pred_wide = preds.unstack()
    smooth = int(s.get("score_smoothing_days", 1))
    if smooth > 1:
        pred_wide = pred_wide.rolling(smooth, min_periods=1).mean()
    band = float(s.get("rebalance_band", 0.01))
    o, c = state.panel["open"], state.panel["close"]
    dates = c.index[c.index >= pred_wide.index.min()]
    cost = float(mc.get("cost_bps_per_side", 10)) / 1e4
    from ..data.lots import lots_for
    lot = lots_for(cfg, state.market)
    frac = bool(mc.get("allow_fractional", False))
    max_pos = float(market_param(cfg, state.market, "max_position_pct", "risk", 0.15))
    capital = float(mc.get("starting_capital", 100000))
    every = int(market_param(cfg, state.market, "rebalance_every_days", "strategy", 5))
    flat_fee = float(mc.get("flat_fee_per_sell", 0) or 0)
    fees_paid = 0.0
    kill_dd = float(risk.get("max_drawdown_kill_pct", 0.15))

    stop_loss = float(risk.get("stop_loss_pct", 0) or 0)
    trail = float(risk.get("trailing_stop_pct", 0) or 0)
    stop_cool = int(risk.get("stop_cooloff_days", 10))
    basis: dict[str, float] = {}       # average cost per held stock
    high: dict[str, float] = {}        # highest close since bought
    stop_sells: set[str] = set()
    blocked: dict[str, int] = {}       # ticker -> day index until which no re-buy
    cash, shares = capital, {}
    equity_hist, trades, banned_log = {}, [], []
    peak, killed_until, pending = capital, -1, None
    traded_value = 0.0

    for i, d in enumerate(dates):
        # 0) stop-loss / trailing-stop exits decided at yesterday's close
        if stop_sells:
            px_open = o.loc[d]
            for t in list(stop_sells):
                p = px_open.get(t, np.nan)
                if t in shares and not math.isnan(p):
                    q = shares.pop(t)
                    cash += q * p * (1 - cost) - flat_fee
                    fees_paid += flat_fee
                    traded_value += q * p
                    trades.append((d, t, "SELL", q, p))
                    basis.pop(t, None)
                    high.pop(t, None)
                    blocked[t] = i + stop_cool
            stop_sells = set()
            if pending is not None:
                pending = {t: w for t, w in pending.items() if blocked.get(t, -1) < i}
        # 1) execute yesterday's decision at today's open
        if pending is not None:
            targets = pending
            px_open = o.loc[d]
            eq_open = cash + sum(q * px_open.get(t, np.nan) for t, q in shares.items()
                                 if not math.isnan(px_open.get(t, np.nan)))
            want = {}
            px_dict = {t: float(px_open.get(t)) for t in targets if not math.isnan(px_open.get(t, np.nan))}
            targets = affordable(targets, eq_open, px_dict, lot, frac, max_pos, held=set(shares))
            for t, w in targets.items():
                p = px_open.get(t, np.nan)
                if p and not math.isnan(p) and p > 0:
                    want[t] = round(w * eq_open / p, 4) if frac else math.floor(w * eq_open / p / lot[t]) * lot[t]
            for t in list(shares):                                     # sells first
                tgt = want.get(t, 0)
                p = px_open.get(t, np.nan)
                if math.isnan(p):
                    continue
                if tgt < shares[t]:
                    q = shares[t] - tgt
                    if tgt > 0 and q * p < band * eq_open:
                        continue
                    cash += q * p * (1 - cost) - flat_fee
                    fees_paid += flat_fee
                    traded_value += q * p
                    trades.append((d, t, "SELL", q, p))
                    shares[t] -= q
                    if shares[t] <= 0:
                        del shares[t]
                        basis.pop(t, None)
                        high.pop(t, None)
            for t, tgt in want.items():                               # then buys
                cur = shares.get(t, 0)
                if tgt > cur:
                    q = tgt - cur
                    p = px_open[t]
                    if cur > 0 and q * p < band * eq_open:
                        continue
                    afford = (math.floor(cash / (p * (1 + cost)) * 1e4) / 1e4) if frac else \
                        math.floor(cash / (p * (1 + cost)) / lot[t]) * lot[t]
                    q = min(q, afford)
                    if q <= 0:
                        continue
                    cash -= q * p * (1 + cost)
                    traded_value += q * p
                    trades.append((d, t, "BUY", q, p))
                    basis[t] = (basis.get(t, 0.0) * cur + q * p * (1 + cost)) / (cur + q)
                    high[t] = max(high.get(t, 0.0), p)
                    shares[t] = cur + q
            pending = None

        # 2) mark to market at the close
        px = c.loc[d]
        eq = cash + sum(q * px.get(t, 0.0) for t, q in shares.items() if not math.isnan(px.get(t, np.nan)))
        equity_hist[d] = eq
        peak = max(peak, eq)
        if stop_loss > 0 or trail > 0:
            for t in list(shares):
                p = px.get(t, np.nan)
                if math.isnan(p):
                    continue
                high[t] = max(high.get(t, p), p)
                if (stop_loss > 0 and p < basis.get(t, p) * (1 - stop_loss)) or \
                        (trail > 0 and p < high[t] * (1 - trail)):
                    stop_sells.add(t)

        # 3) risk: drawdown kill switch (in live trading a human must resume;
        #    here we simulate a resume after a cool-off period)
        if killed_until >= 0 and i == killed_until + 1:
            peak = eq                          # re-arm from the new level
        if i <= killed_until:
            continue
        if eq < peak * (1 - kill_dd):
            pending = {}                       # liquidate at next open
            killed_until = i + kill_cooloff_days
            banned_log.append((d, "KILL", f"drawdown {(1 - eq / peak):.1%}"))
            continue

        # 4) decide (every N days) using info up to today's close
        if i % every == 0 and d in pred_wide.index:
            scores = pred_wide.loc[d].dropna()
            if len(scores) >= 5 or str(s.get("pattern", "")).startswith("fund:"):
                scores = scores.drop(labels=[t for t, until in blocked.items() if until >= i and t in scores.index])
                targets, table, banned = compute_targets(state, d, scores, set(shares) - stop_sells, cfg, equity=eq)
                targets = {t: w for t, w in targets.items() if t not in stop_sells}
                for t, sc in banned.items():
                    banned_log.append((d, t, f"manip {sc:.2f}"))
                pending = targets

    equity = pd.Series(equity_hist)
    years = max(len(equity) / 252, 1e-9)
    turnover = traded_value / max(equity.mean(), 1e-9) / years
    bench = state.bench.reindex(equity.index).ffill()
    bench = bench / bench.iloc[0] * capital
    ew = (1 + c.loc[equity.index].pct_change(fill_method=None).mean(axis=1).fillna(0)).cumprod() * capital
    stats = perf_stats(equity, bench, n_trials=n_trials, turnover=turnover)
    if flat_fee:
        stats["flat_fees_per_year_pct"] = float(fees_paid / max(equity.mean(), 1e-9) / years)
    tr = pd.DataFrame(trades, columns=["date", "ticker", "side", "qty", "price"])
    return BacktestResult(state.market, equity, bench, ew, tr, stats, perf_stats(bench), perf_stats(ew),
                          ic, state.exposure.reindex(equity.index), banned_log)
