"""End-of-day summary: what the portfolio is worth, what changed, what it did, and why.

Used for the Telegram message, the email report, and `python -m fundforge summary`.
"""
from __future__ import annotations

import html
import json

import pandas as pd

from .config import Config
from .storage import Store

SYM = {"INR": "₹", "USD": "$", "HKD": "HK$"}


def _money(x: float, cur: str) -> str:
    s = SYM.get(cur, cur + " ")
    sign = "-" if x < 0 else ""
    return f"{sign}{s}{abs(x):,.2f}"


def _exposure_now(cfg: Config, m: str, state) -> float | None:
    """Share of the target invested under this market's risk rule (brake / trend / plain / vol)."""
    if state is None:
        return None
    from .pipeline import risk_exposure, strategy_cfg
    control = strategy_cfg(cfg, m).get("risk_control", "brake")
    if control == "brake":
        return float(state.exposure.iloc[-1])
    return float(risk_exposure(state, state.bench.dropna().index[-1], control))


def market_summary(store: Store, cfg: Config, m: str, state=None) -> dict:
    mc = cfg.market(m)
    cur = mc.get("currency", "")
    start_cap = float(mc.get("starting_capital", 0))
    eq = store.equity_curve(m)
    out: dict = {"market": m, "currency": cur, "starting_capital": start_cap}
    if eq.empty:
        out["status"] = "no data yet"
        return out
    last = eq.iloc[-1]
    prev_eq = float(eq.iloc[-2]["equity"]) if len(eq) > 1 else start_cap
    day = str(last["ts"])[:10]
    bench = eq["benchmark"].dropna()
    # the index's close on the day BEFORE the run started, so day 1 (and "since start") compare fairly
    base = None
    if state is not None and getattr(state, "bench", None) is not None and len(state.bench) > 1:
        first_day = pd.Timestamp(str(eq.iloc[0]["ts"])[:10])
        before = state.bench[state.bench.index < first_day].dropna()
        base = float(before.iloc[-1]) if len(before) else None
        if len(bench) == 1:
            prev = state.bench[state.bench.index < pd.Timestamp(day)].dropna()
            if len(prev):
                bench = pd.concat([pd.Series([float(prev.iloc[-1])]), bench.reset_index(drop=True)])
    out.update({
        "day": day, "equity": float(last["equity"]), "cash": float(last["cash"]),
        "day_pnl": float(last["equity"]) - prev_eq,
        "day_pct": float(last["equity"]) / prev_eq - 1 if prev_eq else 0.0,
        "total_pnl": float(last["equity"]) - start_cap,
        "total_pct": float(last["equity"]) / start_cap - 1 if start_cap else 0.0,
        "bench_day_pct": float(bench.iloc[-1] / bench.iloc[-2] - 1) if len(bench) > 1 else None,
        "bench_total_pct": (float(bench.iloc[-1] / base - 1) if base else
                            float(bench.iloc[-1] / bench.iloc[0] - 1) if len(bench) > 1 else None),
        "peak_drawdown_pct": float(eq["equity"].iloc[-1] / max(eq["equity"].max(), start_cap) - 1),
    })
    try:                                                        # where the profit or loss came from
        from zoneinfo import ZoneInfo
        from .fees import filled, split_pnl
        why = split_pnl(filled(store, m, ZoneInfo(str(mc.get("timezone", "UTC")))), mc, out["total_pnl"], day)
        if out["bench_total_pct"] is not None:
            why["index_would_be"] = round(start_cap * out["bench_total_pct"], 4)
        out["why"] = why
    except Exception:
        pass
    close = prev_close = None
    if state is not None:
        c = state.panel["close"]
        close = c.iloc[-1]
        prev_close = c.iloc[-2] if len(c) > 1 else None
    rows = []
    for t, (q, avg) in sorted(store.get_positions(m).items()):
        px = float(close.get(t)) if close is not None and pd.notna(close.get(t)) else avg
        pc = float(prev_close.get(t)) if prev_close is not None and pd.notna(prev_close.get(t)) else None
        rows.append({"ticker": t, "name": state.names.get(t, t) if state is not None else t, "qty": q,
                     "avg_price": avg, "last": px, "value": q * px,
                     "pnl_pct": px / avg - 1 if avg else 0.0,
                     "day_pct": (px / pc - 1) if pc else None})
    out["positions"] = rows
    orders = store.query_df(
        "SELECT ticker, side, qty, price, status, reason FROM orders WHERE market=? AND ts LIKE ? ORDER BY id",
        (m, day + "%"))
    out["orders"] = orders.to_dict("records")
    flags = store.query_df("SELECT ticker, score, reasons FROM flags WHERE market=? AND ts=?", (m, day))
    out["flags"] = flags.to_dict("records")
    out["risk"] = {
        "kill_switch": bool(store.kv_get(f"kill:{m}", False) or store.kv_get("kill_switch", False)),
        "halted": bool(store.kv_get(f"halt:{m}:{day}", False) or store.kv_get(f"halt_next:{m}", False)),
        "regime": str(state.regime.iloc[-1]) if state is not None else None,
        "exposure": _exposure_now(cfg, m, state),
    }
    from .pipeline import strategy_cfg
    sm = strategy_cfg(cfg, m)
    start = str(cfg.market(m).get("force_rebalance_from") or "")
    out["picker"] = {"from": start if start > day else None, "was": cfg.market(m).get("until_then"),"pattern": sm.get("pattern") or "ai_daily", "risk_control": sm.get("risk_control", "brake")}
    return out


def render_text(summaries: list[dict], title: str = "FundForge daily report") -> str:
    lines = [title]
    for s in summaries:
        cur = s.get("currency", "")
        if s.get("status"):
            lines.append(f"\n{s['market']}: {s['status']}")
            continue
        bd = s.get("bench_day_pct")
        lines.append(
            f"\n{s['market']} ({s['day']}): equity {_money(s['equity'], cur)}  "
            f"today {_money(s['day_pnl'], cur)} ({s['day_pct']:+.2%})"
            + (f", index {bd:+.2%}" if bd is not None else "")
            + f"  |  since start {s['total_pct']:+.2%}")
        for p in s["positions"]:
            dp = f"{p['day_pct']:+.1%} today, " if p.get("day_pct") is not None else ""
            lines.append(f"  {p['ticker']}: {p['qty']:g} @ {p['avg_price']:,.2f} -> {p['last']:,.2f} "
                         f"({dp}{p['pnl_pct']:+.1%} total)")
        if not s["positions"]:
            lines.append("  no positions (all cash)")
        done = [o for o in s["orders"] if o["status"] in ("filled", "submitted")]
        for o in done:
            lines.append(f"  traded: {o['side']} {o['qty']:g} {o['ticker']} @ {o['price']:,.2f}")
        rej = [o for o in s["orders"] if o["status"] in ("rejected", "vetoed")]
        if rej:
            lines.append(f"  blocked by risk rules: {len(rej)} (e.g. {rej[0]['ticker']}: {rej[0]['reason']})")
        for f in s["flags"]:
            lines.append(f"  manipulation flag: {f['ticker']} {f['score']:.2f} ({f['reasons']})")
        r = s["risk"]
        state_txt = "KILL SWITCH ON" if r["kill_switch"] else ("buys halted" if r["halted"] else "normal")
        lines.append(f"  risk: {state_txt}; market regime {r.get('regime')} "
                     f"(investing {(r.get('exposure') or 0):.0%} of the target)")
    return "\n".join(lines)


def render_html(summaries: list[dict], title: str = "FundForge daily report", note: str = "") -> str:
    e = html.escape
    parts = [f"<div style='font-family:Segoe UI,Arial,sans-serif;max-width:720px'><h2>{e(title)}</h2>"]
    if note:
        parts.append(f"<p style='background:#fff4e5;padding:8px 10px;border-radius:6px'>{e(note)}</p>")
    for s in summaries:
        cur = s.get("currency", "")
        if s.get("status"):
            parts.append(f"<h3>{e(s['market'])}</h3><p>{e(s['status'])}</p>")
            continue
        col = "#1a7f4b" if s["day_pnl"] >= 0 else "#c0392b"
        bd = s.get("bench_day_pct")
        parts.append(
            f"<h3>{e(s['market'])} — {e(s['day'])}</h3>"
            f"<p><b>Equity {e(_money(s['equity'], cur))}</b> · today "
            f"<b style='color:{col}'>{e(_money(s['day_pnl'], cur))} ({s['day_pct']:+.2%})</b>"
            + (f" · index {bd:+.2%}" if bd is not None else "")
            + f" · since start {s['total_pct']:+.2%} · cash {e(_money(s['cash'], cur))}</p>")
        if s["positions"]:
            parts.append("<table style='border-collapse:collapse;font-size:13px'><tr>"
                         + "".join(f"<th style='text-align:left;padding:4px 8px;border-bottom:1px solid #ddd'>{h}</th>"
                                   for h in ("Stock", "Qty", "Bought at", "Last", "Today", "Total")) + "</tr>")
            for p in s["positions"]:
                dp = f"{p['day_pct']:+.1%}" if p.get("day_pct") is not None else "–"
                parts.append("<tr>" + "".join(
                    f"<td style='padding:4px 8px;border-bottom:1px solid #eee'>{e(str(v))}</td>" for v in (
                        f"{p['ticker']} ({p['name']})", f"{p['qty']:g}", f"{p['avg_price']:,.2f}",
                        f"{p['last']:,.2f}", dp, f"{p['pnl_pct']:+.1%}")) + "</tr>")
            parts.append("</table>")
        else:
            parts.append("<p>No positions (all cash).</p>")
        done = [o for o in s["orders"] if o["status"] in ("filled", "submitted")]
        if done:
            parts.append("<p><b>Trades:</b> " + "; ".join(
                e(f"{o['side']} {o['qty']:g} {o['ticker']} @ {o['price']:,.2f}") for o in done) + "</p>")
        rej = [o for o in s["orders"] if o["status"] in ("rejected", "vetoed")]
        if rej:
            parts.append("<p><b>Blocked by risk rules:</b> " + "; ".join(
                e(f"{o['ticker']} ({o['reason']})") for o in rej[:6]) + "</p>")
        if s["flags"]:
            parts.append("<p><b>Manipulation flags:</b> " + "; ".join(
                e(f"{f['ticker']} {f['score']:.2f}") for f in s["flags"]) + "</p>")
        r = s["risk"]
        parts.append(f"<p style='color:#666'>Risk: {'KILL SWITCH ON' if r['kill_switch'] else ('buys halted' if r['halted'] else 'normal')}"
                     f" · regime {e(str(r.get('regime')))} (investing {(r.get('exposure') or 0):.0%} of target)</p>")
    parts.append("<p style='color:#888;font-size:12px'>Paper trading: simulated money, real prices. Not investment advice.</p></div>")
    return "".join(parts)


def to_json(summaries: list[dict]) -> str:
    return json.dumps(summaries, default=str, indent=2)
