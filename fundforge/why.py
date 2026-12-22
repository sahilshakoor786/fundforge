"""`why`: where each market's profit or loss came from, stock by stock, from the saved orders."""
from __future__ import annotations

from .config import Config
from .engine import Engine
from .fees import SLIP, filled, split_pnl, with_fees


def by_stock(rows: list[tuple], mc: dict, last: dict[str, float]) -> dict[str, dict]:
    """{ticker: what its price did, what trading it cost, still held?} (prices before the paper broker's gap)."""
    out: dict[str, dict] = {}
    q_now: dict[str, float] = {}
    for _, t, side, q, px, fee in with_fees(rows, mc):
        r = out.setdefault(t, {"shares": 0.0, "costs": 0.0, "held": False})
        seen = px / (1 + SLIP) if side == "BUY" else px / (1 - SLIP)
        r["shares"] += -q * seen if side == "BUY" else q * seen
        r["costs"] -= fee + abs(px - seen) * q
        q_now[t] = q_now.get(t, 0.0) + (q if side == "BUY" else -q)
    for t, q in q_now.items():
        if abs(q) > 1e-9:
            out[t]["shares"] += q * last.get(t, 0.0)
            out[t]["held"] = True
    return out


def cmd_why(cfg: Config, args) -> None:
    e = Engine(cfg)
    for m, mk in e.markets.items():
        eq = e.store.equity_curve(m)
        rows = filled(e.store, m, mk.tz)
        if eq.empty or not rows:
            continue
        day, mc = str(eq.iloc[-1]["ts"])[:10], cfg.market(m)
        rows = [r for r in rows if str(r[0]) <= day]
        total = float(eq.iloc[-1]["equity"]) - float(mc["starting_capital"])
        s = split_pnl(rows, mc, total, day)
        hist = e.pipe.provider.history(sorted({r[1] for r in rows}), eq_start(day), None)
        last = {t: float(h["close"].loc[:day].iloc[-1]) for t, h in hist.items() if len(h.loc[:day])}
        print(f"{m} up to {day}: total {total:+,.2f} = shares {s['shares']:+,.2f}, fees and trading costs {s['costs']:+,.2f} "
              f"({s['orders']} orders, {s['traded']:,.0f} traded)")
        for t, r in sorted(by_stock(rows, mc, last).items(), key=lambda kv: kv[1]["shares"] + kv[1]["costs"]):
            print(f"   {t:<14} shares {r['shares']:>+9.2f}  costs {r['costs']:>+8.2f}  total {r['shares'] + r['costs']:>+9.2f}  {'held' if r['held'] else 'sold'}")


def eq_start(day: str):
    from datetime import date, timedelta
    return date.fromisoformat(day) - timedelta(days=15)
