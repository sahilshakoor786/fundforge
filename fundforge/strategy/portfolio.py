"""Turn signals into target weights, and target weights into orders.

Design choices taken straight from what went wrong in public AI-trading tests:
the biggest losers over-traded. So: a hold buffer (a stock you own is kept while
it stays in the top `top_k * hold_buffer`), weekly rebalancing, a minimum trade
size, and inverse-volatility weights with a hard per-stock cap.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd


def combine_signals(ml: pd.Series, sentiment: pd.Series | None, manip: pd.Series | None,
                    w: dict) -> pd.Series:
    idx = ml.index
    ml_r = ml.rank(pct=True) - 0.5
    sent = (sentiment.reindex(idx).fillna(0) if sentiment is not None else pd.Series(0.0, index=idx))
    sent_r = sent.rank(pct=True) - 0.5 if sent.abs().sum() > 0 else sent * 0
    man = manip.reindex(idx).fillna(0) if manip is not None else pd.Series(0.0, index=idx)
    return (w.get("ml", 1.0) * ml_r + w.get("sentiment", 0.25) * sent_r
            - w.get("manipulation_penalty", 1.0) * man)


def select_and_weight(combined: pd.Series, vol: pd.Series, held: set[str], banned: set[str],
                      top_k: int, hold_buffer: float = 2.0, weighting: str = "inverse_vol",
                      max_pos: float = 0.15, gross: float = 0.95,
                      sectors: dict[str, str] | None = None, max_per_sector: int = 0) -> dict[str, float]:
    ranked = combined.drop(labels=[t for t in banned if t in combined.index]).dropna()
    ranked = ranked.sort_values(ascending=False)
    if ranked.empty or gross <= 0:
        return {}
    buffer_set = set(ranked.index[: max(top_k, int(math.ceil(top_k * hold_buffer)))])
    chosen = [t for t in ranked.index if t in held and t in buffer_set][:top_k]
    per: dict[str, int] = {}
    if sectors and max_per_sector > 0:
        for t in chosen:
            per[sectors.get(t, t)] = per.get(sectors.get(t, t), 0) + 1
    for t in ranked.index:
        if len(chosen) >= top_k:
            break
        if t in chosen:
            continue
        if sectors and max_per_sector > 0:
            sec = sectors.get(t, t)
            if per.get(sec, 0) >= max_per_sector:
                continue            # already enough of this industry
            per[sec] = per.get(sec, 0) + 1
        chosen.append(t)
    if weighting == "inverse_vol":
        v = vol.reindex(chosen)
        floor = np.nanpercentile(vol.dropna(), 10) if vol.notna().any() else 0.01
        v = v.fillna(v.median() if v.notna().any() else 0.02).clip(lower=max(floor, 1e-4))
        raw = 1 / v
    else:
        raw = pd.Series(1.0, index=chosen)
    w = raw / raw.sum() * gross
    w = w.clip(upper=max_pos)          # excess stays in cash: conservative by design
    return {t: float(x) for t, x in w.items() if x > 0}


def affordable(targets: dict[str, float], equity: float, prices: dict[str, float], lot_size: int = 1,
               allow_fractional: bool = False, max_pos: float = 1.0, held: set[str] | None = None) -> dict[str, float]:
    """Drop targets where even one lot costs more than the slot (small accounts),
    and hand their weight to the remaining names, never above `max_pos`."""
    if allow_fractional or not targets or equity <= 0:
        return dict(targets)
    from ..data.lots import as_lots
    lots = as_lots(lot_size)
    held = held or set()
    keep = {t: w for t, w in targets.items()
            if t in held or (prices.get(t) and w * equity >= prices[t] * lots[t])}
    dropped = sum(w for t, w in targets.items() if t not in keep)
    if not keep or dropped <= 0:
        return keep
    for _ in range(3):  # redistribute pro-rata, respecting the cap
        room = {t: max_pos - w for t, w in keep.items() if w < max_pos - 1e-9}
        if dropped <= 1e-9 or not room:
            break
        tot = sum(keep[t] for t in room)
        given = 0.0
        for t in room:
            add = min(room[t], dropped * keep[t] / tot)
            keep[t] += add
            given += add
        dropped -= given
    return keep


@dataclass
class PlannedOrder:
    ticker: str
    side: str          # BUY | SELL
    qty: float
    ref_price: float
    reason: str = ""


def targets_to_orders(targets: dict[str, float], equity: float, prices: dict[str, float],
                      positions: dict[str, float], lot_size: int = 1, min_trade_pct: float = 0.01,
                      allow_fractional: bool = False, max_pos: float = 0.15) -> list[PlannedOrder]:
    from ..data.lots import as_lots
    lots = as_lots(lot_size)
    orders: list[PlannedOrder] = []
    targets = affordable(targets, equity, prices, lot_size, allow_fractional, max_pos,
                         held={t for t, q in positions.items() if q})
    tickers = set(targets) | {t for t, q in positions.items() if q}
    for t in sorted(tickers):
        px = prices.get(t)
        if not px or px <= 0 or not np.isfinite(px):
            continue
        cur = positions.get(t, 0.0)
        want_val = targets.get(t, 0.0) * equity
        if allow_fractional:
            tgt = round(want_val / px, 4)
        else:
            tgt = math.floor(want_val / px / lots[t]) * lots[t]
        delta = tgt - cur
        if abs(delta) < 1e-9:
            continue
        full_exit = tgt == 0 and cur > 0
        if not full_exit and abs(delta) * px < min_trade_pct * equity:
            continue
        side = "BUY" if delta > 0 else "SELL"
        reason = "exit" if full_exit else ("new" if cur == 0 else "resize")
        orders.append(PlannedOrder(t, side, abs(delta), px, reason))
    orders.sort(key=lambda o: 0 if o.side == "SELL" else 1)    # free cash before buying
    return orders


def sweep_orders(funds: dict[str, float], equity: float, cash: float, prices: dict[str, float], held: dict[str, float],
                 lot_size=1, fractional: bool = False, max_pos: float = 1.0, min_order: float = 0.0,
                 keep_cash: float = 0.05) -> list[PlannedOrder]:
    """Buys (never sells) that move idle cash into the funds furthest below their share."""
    from ..data.lots import as_lots
    lots = as_lots(lot_size)
    idle = cash - keep_cash * equity
    val = {t: held.get(t, 0.0) * prices.get(t, 0.0) for t in funds}
    want: dict[str, float] = {}
    for limit in (lambda t: funds[t] * equity, lambda t: max_pos * equity):       # up to its share first, then up to the cap
        for t in sorted(funds, key=lambda x: val[x] / funds[x]):
            px = prices.get(t)
            if not px or px <= 0:
                continue
            room = min(idle, limit(t) - val[t]) / (px * 1.002)
            q = math.floor(room * 1e4) / 1e4 if fractional else math.floor(room / lots[t]) * lots[t]
            if q > 0:
                want[t] = want.get(t, 0.0) + q
                val[t] += q * px
                idle -= q * px * 1.002
    return [PlannedOrder(t, "BUY", q, prices[t], "idle cash") for t, q in want.items() if q * prices[t] >= min_order]
