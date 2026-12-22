"""What a trade costs, in one place (paper broker, money record and reports all use this).

India: a share leaving your demat account costs a flat ~Rs 16 per company per day. Bought and sold on the
same day, it never enters the account, so that fee is not charged. Hong Kong: brokers ask a minimum per order.
"""
from __future__ import annotations

from datetime import datetime, timezone

SLIP = 5e-4                                                  # paper fills are this much worse than the price seen


def order_fee(side: str, q: float, px: float, cost: float, flat: float = 0.0, min_fee: float = 0.0,
              bought_today: float = 0.0) -> float:
    fee = max(q * px * cost, min_fee)
    if side == "SELL" and flat and bought_today + 1e-9 < q:
        fee += flat
    return fee


def fee_terms(mc: dict, day) -> dict:
    """The market's fee terms on a day. min_order_fee and the same-day rule start on fee_rules_from."""
    new = str(day) >= str(mc.get("fee_rules_from") or "9999")
    return {"cost": float(mc.get("cost_bps_per_side", 10)) / 1e4, "flat": float(mc.get("flat_fee_per_sell", 0) or 0),
            "min_fee": float(mc.get("min_order_fee", 0) or 0) if new else 0.0, "same_day": new}


def filled(store, m: str, tz) -> list[tuple]:
    """(local day, ticker, side, qty, price) of every filled order, oldest first."""
    o = store.query_df("SELECT ts, ticker, side, qty, price FROM orders WHERE market=? AND status='filled' ORDER BY id", (m,))
    out = []
    for r in o.itertuples():
        t = datetime.fromisoformat(r.ts)
        t = t if t.tzinfo else t.replace(tzinfo=timezone.utc)
        out.append((t.astimezone(tz).date(), r.ticker, r.side, float(r.qty), float(r.price)))
    return out


def with_fees(rows: list[tuple], mc: dict) -> list[tuple]:
    """Each order plus the fee it paid."""
    got: dict[tuple, float] = {}
    out = []
    for d, t, side, q, px in rows:
        k = fee_terms(mc, d)
        fee = order_fee(side, q, px, k["cost"], k["flat"], k["min_fee"], got.get((d, t), 0.0) if k["same_day"] else 0.0)
        if side == "BUY":
            got[(d, t)] = got.get((d, t), 0.0) + q
        out.append((d, t, side, q, px, fee))
    return out


def split_pnl(rows: list[tuple], mc: dict, total: float, day=None) -> dict:
    """Profit so far = what the shares did + what trading cost. Costs = fees + the gap between the price
    seen and the price paid."""
    paid = [(q * px, fee) for d, _, _, q, px, fee in with_fees(rows, mc) if day is None or str(d) <= str(day)]
    costs = sum(f for _, f in paid) + sum(v for v, _ in paid) * SLIP
    return {"shares": round(total + costs, 4), "costs": round(-costs, 4), "traded": round(sum(v for v, _ in paid), 2),
            "orders": len(paid)}
