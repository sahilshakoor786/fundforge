"""`mistakes`: for all six pots, how far behind (or ahead of) simply holding the index, and what caused it.

gap = profit - what the same money would have made in the index since the evening before the start
    = idle money (cash while the index moved) + costs (fees, price gap) + picks (the rest: which shares, and when)
Cash of a day = average of that morning's and that evening's share of the pot.
"""
from __future__ import annotations

from zoneinfo import ZoneInfo

import pandas as pd

from .fees import SLIP, filled, split_pnl
from .storage import Store


def split_gap(days: list[tuple[float, float, float]], start: float, base: float, costs: float) -> dict:
    """days = [(value, cash, index)] at each close, oldest first; costs > 0."""
    v0, c0, b0, idle = start, 1.0, base, 0.0
    for v, c, b in days:
        c1 = c / v
        idle -= (c0 + c1) / 2 * (b / b0 - 1) * v0
        v0, c0, b0 = v, c1, b
    profit, index = v0 - start, start * (b0 / base - 1)
    gap = profit - index
    return {"profit": profit, "index": index, "gap": gap, "idle": idle, "costs": -costs, "picks": gap - idle + costs}


def cmd_mistakes(cfg, args) -> None:
    from .engine import Engine
    e = Engine(cfg)
    ev = cfg.get("events", {}) or {}
    evs = Store(cfg.resolve(ev.get("db_path", "data/events_paper.db")))
    fx = {"INR": 1.0}
    fx.update({"USD": args.usd, "HKD": args.hkd})
    try:
        fx.update({k: float(v) for k, v in (e.fx_to_inr() or {}).items() if v})
    except Exception:
        pass
    tot: dict[str, float] = {}
    lines = []
    for m, mk in e.markets.items():
        mc = cfg.market(m)
        tz, cur = ZoneInfo(str(mc.get("timezone", "UTC"))), mc.get("currency", "INR")
        main = e.store.equity_curve(m)
        if main.empty:
            continue
        main["day"] = main["ts"].str[:10]
        first, bt = main["day"].iloc[0], mc.get("benchmark")
        h = e.pipe.provider.history([bt], pd.Timestamp(first).date() - pd.Timedelta(days=15), None)[bt]["close"]
        base = float(h[h.index < pd.Timestamp(first)].iloc[-1])
        idx = dict(zip(main["day"], main["benchmark"].astype(float)))
        for name, store, key, cap in ((f"{m} main", e.store, m, float(mc["starting_capital"])),
                                      (f"{m} news", evs, f"{m}_EV", float((ev.get("markets") or {}).get(m, {}).get("capital", 0)))):
            eq = store.equity_curve(key)
            if eq.empty or not cap:
                continue
            eq["day"] = eq["ts"].str[:10]
            # the news trader stamps its close in UTC, same calendar day as the session in all three markets
            eq = eq.drop_duplicates("day", keep="last")
            eq = eq[eq["day"].isin(idx)]
            days = [(float(r.equity), float(r.cash), idx[r.day]) for r in eq.itertuples()]
            rows = [r for r in filled(store, key, tz) if len(eq) and str(r[0]) <= eq["day"].iloc[-1]]
            if key == m:
                costs = -split_pnl(rows, mc, 0.0)["costs"]
            else:
                k = ev["markets"][m]
                costs = sum(q * px for _, _, _, q, px in rows) * (float(k.get("cost_bps_per_side", 15)) + float(k.get("slippage_bps", 10))) / 1e4
            g = split_gap(days, cap, base, costs)
            r = fx.get(cur, 1.0)
            lines.append(f"{name:<9} {len(days)} days  " + "  ".join(f"{k} {g[k]:>+9.2f}" for k in ("profit", "index", "gap", "idle", "costs", "picks"))
                         + f"  {cur}   gap in rupees {g['gap'] * r:+,.0f}")
            for k in g:
                tot[k] = tot.get(k, 0.0) + g[k] * r
    print("=== mistakes === behind or ahead of holding the index, and why (pretend money)")
    print("\n".join(lines))
    if tot:
        print("ALL, in rupees: " + "  ".join(f"{k} {tot[k]:+,.0f}" for k in ("profit", "index", "gap", "idle", "costs", "picks")))
    # side tests: a pick that "moved" more than 25% in days is almost surely a price error or an unadjusted split
    for m in e.markets:
        for pat in (cfg.get("pattern_shadow.patterns", []) or []):
            rec = e.store.kv_get(f"shadow:{m}:{pat}") or {}
            ent = rec.get("entry") or {}
            if not ent:
                continue
            hist = e.pipe.provider.history(sorted(ent), pd.Timestamp.today().date() - pd.Timedelta(days=15), None)
            for t, p in ent.items():
                now = float(hist[t]["close"].iloc[-1]) if t in hist and len(hist[t]) else float("nan")
                if p and not abs(now / p - 1) <= 0.25:
                    print(f"CHECK side test {m} {pat}: {t} entry {p:,.2f} now {now:,.2f}; last closes "
                          + ", ".join(f"{i:%d %b} {x:,.2f}" for i, x in hist[t]["close"].tail(5).items()) if t in hist else f"CHECK {t}: no prices")
