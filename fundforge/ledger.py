"""The money record, rebuilt from facts: filled orders x official closing prices.

The daily equity numbers used to be saved once, with whatever prices were at hand. This replays every
filled order from the starting capital and values each finished day at its real close, so a late or
half-day price can never stay in the record. It rewrites nothing unless the replayed cash matches the
broker's cash to the paisa.
"""
from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd

from .config import Config
from .storage import Store


def replay(store: Store, cfg: Config, m: str, days: list, tz) -> tuple[dict, float]:
    """{day: (cash, {ticker: qty})} at each close in `days`, and the cash after every order."""
    mc = cfg.market(m)
    cost, fee = float(mc.get("cost_bps_per_side", 10)) / 1e4, float(mc.get("flat_fee_per_sell", 0) or 0)
    o = store.query_df("SELECT ts, ticker, side, qty, price FROM orders WHERE market=? AND status='filled' ORDER BY id", (m,))
    cash, pos, out, i = float(mc.get("starting_capital", 0)), {}, {}, 0
    rows = [(datetime.fromisoformat(r.ts), r.ticker, r.side, float(r.qty), float(r.price)) for r in o.itertuples()]
    rows = [((t if t.tzinfo else t.replace(tzinfo=timezone.utc)).astimezone(tz).date(), *r) for t, *r in rows]

    def apply(row):
        nonlocal cash
        _, t, side, q, px = row
        if side == "BUY":
            cash -= q * px * (1 + cost)
            pos[t] = pos.get(t, 0.0) + q
        else:
            cash += q * px * (1 - cost) - fee
            pos[t] = pos.get(t, 0.0) - q
            if abs(pos[t]) < 1e-9:
                pos.pop(t)
    for d in sorted(days):
        while i < len(rows) and rows[i][0] <= d:
            apply(rows[i])
            i += 1
        out[d] = (cash, dict(pos))
    while i < len(rows):
        apply(rows[i])
        i += 1
    return out, cash


def rebuild_equity(store: Store, cfg: Config, m: str, close: pd.DataFrame, bench: pd.Series, tz,
                   last_day, mode: str = "paper", keep_days: int = 10) -> list[dict]:
    """Re-value the last `keep_days` finished sessions up to `last_day`. Returns what changed."""
    first = store.query_df("SELECT MIN(ts) AS ts FROM equity WHERE market=?", (m,))["ts"].iloc[0]
    if not first:
        return []
    first = pd.Timestamp(str(first)[:10]).date()
    days = [d.date() for d in close.index if first <= d.date() <= last_day][-keep_days:]
    if not days:
        return []
    book, end_cash = replay(store, cfg, m, days, tz)
    if abs(end_cash - float(store.get_cash(m) or 0.0)) > 0.01:
        store.alert("WARN", f"ledger check: replayed cash {end_cash:,.2f} differs from broker cash "
                            f"{float(store.get_cash(m) or 0):,.2f}; record left as it is", m)
        return []
    old = {str(r.ts)[:10]: float(r.equity) for r in store.equity_curve(m).itertuples()}
    changes = []
    for d in days:
        cash, pos = book[d]
        px = close.loc[pd.Timestamp(d)]
        if any(px.get(t) != px.get(t) or px.get(t) is None for t in pos):
            continue                                     # a held stock has no close yet: leave this day alone
        eq = cash + sum(q * float(px[t]) for t, q in pos.items())
        b = bench.get(pd.Timestamp(d))
        was = old.get(d.isoformat())
        store.record_equity(m, eq, cash, float(b) if b == b and b is not None else None, mode, ts=d.isoformat())
        if was is None or abs(was - eq) > 0.005:
            changes.append({"market": m, "day": d.isoformat(), "was": was, "now": round(eq, 2)})
    return changes
