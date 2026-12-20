"""Self-contained HTML dashboards (no internet, no JS libraries needed).

backtest_report(results)  -> strategy vs benchmark, risk stats, trades, surveillance bans
live_report(store, cfg)   -> equity per market, positions, orders, signals, flags, alerts
"""
from __future__ import annotations

import html
import math
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

CSS = """
:root{--bg:#f7f7f5;--card:#fff;--ink:#1d1d1f;--mut:#6b6b70;--line:#e4e4e0;--g:#1a7f4b;--r:#c0392b;--a:#2457c5}
*{box-sizing:border-box}body{margin:0;font:14px/1.5 -apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif;background:var(--bg);color:var(--ink)}
header{padding:28px 32px 8px}h1{margin:0;font-size:24px}h2{font-size:17px;margin:0 0 12px}.sub{color:var(--mut)}
main{padding:8px 32px 40px;display:grid;gap:18px}.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:18px 20px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px}
.kpi{border:1px solid var(--line);border-radius:10px;padding:10px 12px}.kpi b{display:block;font-size:20px}.kpi span{color:var(--mut);font-size:12px}
table{border-collapse:collapse;width:100%;font-size:13px}th,td{text-align:left;padding:6px 8px;border-bottom:1px solid var(--line)}th{color:var(--mut);font-weight:600}
td.n,th.n{text-align:right;font-variant-numeric:tabular-nums}.pos{color:var(--g)}.neg{color:var(--r)}
.warn{background:#fff4e5;border-color:#f3c27a}.crit{background:#fdecea;border-color:#e6a39b}
.legend span{display:inline-block;margin-right:14px;font-size:12px;color:var(--mut)}.legend i{display:inline-block;width:14px;height:3px;margin-right:5px;vertical-align:middle}
.note{color:var(--mut);font-size:12px}
"""
COLORS = ["#2457c5", "#9a9aa0", "#d68a1c", "#1a7f4b", "#8e44ad"]


def _e(x) -> str:
    return html.escape(str(x))


def svg_lines(series: dict[str, pd.Series], height: int = 260, width: int = 900, pct_axis: bool = False) -> str:
    series = {k: v.dropna() for k, v in series.items() if v is not None and len(v.dropna()) > 1}
    if not series:
        return "<p class='note'>Not enough data yet.</p>"
    allv = pd.concat(series.values())
    lo, hi = float(allv.min()), float(allv.max())
    if hi - lo < 1e-9:
        hi = lo + 1
    pad = (hi - lo) * 0.06
    lo, hi = lo - pad, hi + pad
    t0 = min(s.index.min() for s in series.values())
    t1 = max(s.index.max() for s in series.values())
    span = max((t1 - t0).total_seconds(), 1)
    L, R, T, B = 60, 10, 10, 24

    def xy(ts, v):
        x = L + (ts - t0).total_seconds() / span * (width - L - R)
        y = T + (hi - v) / (hi - lo) * (height - T - B)
        return f"{x:.1f},{y:.1f}"

    parts = [f"<svg viewBox='0 0 {width} {height}' width='100%' role='img'>"]
    for k in range(5):
        v = lo + (hi - lo) * k / 4
        y = T + (hi - v) / (hi - lo) * (height - T - B)
        lab = f"{v:.0%}" if pct_axis else (f"{v:,.0f}" if abs(v) >= 100 else f"{v:.2f}")
        parts.append(f"<line x1='{L}' x2='{width - R}' y1='{y:.1f}' y2='{y:.1f}' stroke='#eee'/>"
                     f"<text x='{L - 6}' y='{y + 4:.1f}' font-size='11' text-anchor='end' fill='#888'>{lab}</text>")
    for frac, anchor in ((0, "start"), (0.5, "middle"), (1, "end")):
        ts = t0 + (t1 - t0) * frac
        x = L + frac * (width - L - R)
        parts.append(f"<text x='{x:.1f}' y='{height - 6}' font-size='11' text-anchor='{anchor}' fill='#888'>{ts.date()}</text>")
    legend = []
    for i, (name, s) in enumerate(series.items()):
        col = COLORS[i % len(COLORS)]
        step = max(1, len(s) // 600)
        pts = " ".join(xy(ts, v) for ts, v in list(s.items())[::step] + [list(s.items())[-1]])
        parts.append(f"<polyline fill='none' stroke='{col}' stroke-width='{2 if i == 0 else 1.5}' points='{pts}'/>")
        legend.append(f"<span><i style='background:{col}'></i>{_e(name)}</span>")
    parts.append("</svg>")
    return "<div class='legend'>" + "".join(legend) + "</div>" + "".join(parts)


def table(df: pd.DataFrame, num_cols: dict[str, str] | None = None, max_rows: int = 40) -> str:
    if df is None or df.empty:
        return "<p class='note'>Nothing to show.</p>"
    num_cols = num_cols or {}
    head = "".join(f"<th class='{'n' if c in num_cols else ''}'>{_e(c)}</th>" for c in df.columns)
    rows = []
    for _, r in df.head(max_rows).iterrows():
        cells = []
        for c in df.columns:
            v = r[c]
            if c in num_cols and isinstance(v, (int, float, np.floating)) and not pd.isna(v):
                cls = "n" + (" pos" if v > 0 and "%" in num_cols[c] else " neg" if v < 0 and "%" in num_cols[c] else "")
                cells.append(f"<td class='{cls}'>{format(v, num_cols[c])}</td>")
            else:
                cells.append(f"<td>{_e('' if pd.isna(v) else v)}</td>")
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table>"


def kpis(items: list[tuple[str, str]]) -> str:
    return "<div class='grid'>" + "".join(f"<div class='kpi'><span>{_e(a)}</span><b>{_e(b)}</b></div>" for a, b in items) + "</div>"


def page(title: str, subtitle: str, body: str) -> str:
    return (f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
            f"<title>{_e(title)}</title><style>{CSS}</style></head><body><header><h1>{_e(title)}</h1>"
            f"<div class='sub'>{_e(subtitle)}</div></header><main>{body}</main></body></html>")


def _p(x) -> str:
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.1%}"


def _n(x, d=2) -> str:
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{d}f}"


# ------------------------------------------------------------------------------
def backtest_report(results: list, path: str | Path, note: str = "") -> Path:
    cards = []
    if note:
        cards.append(f"<div class='card warn'>{note}</div>")
    for res in results:
        s = res.stats
        dsr = s.get("dsr", float("nan"))
        verdict = ("Passes the luck test (DSR ≥ 0.95)." if dsr >= 0.95 else
                   "Could be luck (Deflated Sharpe < 0.95) — do not trade this live yet.")
        cards.append(f"<div class='card'><h2>{_e(res.market)} — out-of-sample walk-forward backtest</h2>" + kpis([
            ("Strategy CAGR", _p(s.get("cagr"))), ("Benchmark CAGR", _p(s.get("bench_cagr"))),
            ("Equal-weight universe CAGR", _p(res.ew_stats.get("cagr"))),
            ("Max drawdown", _p(s.get("max_drawdown"))), ("Benchmark max DD", _p(s.get("bench_max_drawdown"))),
            ("Sharpe", _n(s.get("sharpe"))), ("Deflated Sharpe (prob.)", _n(dsr)),
            ("Annual turnover", _p(s.get("annual_turnover"))), ("Mean daily IC", _n(res.ic.mean(), 3)),
            ("Years tested", f"{s.get('years')}"),
        ]) + f"<p class='note'>{verdict}</p>" + svg_lines({
            "Strategy": res.equity, "Benchmark": res.benchmark, "Equal-weight universe": res.equal_weight}) + "</div>")
        dd = pd.DataFrame({"Strategy": res.equity / res.equity.cummax() - 1,
                           "Benchmark": res.benchmark / res.benchmark.cummax() - 1})
        cards.append(f"<div class='card'><h2>{_e(res.market)} — drawdowns & market exposure</h2>"
                     + svg_lines({"Strategy drawdown": dd["Strategy"], "Benchmark drawdown": dd["Benchmark"]},
                                 height=200, pct_axis=True)
                     + svg_lines({"Regime exposure (1 = fully invested)": res.exposure}, height=140) + "</div>")
        bans = pd.DataFrame(res.banned_log, columns=["date", "ticker", "why"])
        if not bans.empty:
            bans = bans.groupby("ticker").agg(first=("date", "min"), last=("date", "max"), times=("date", "size"),
                                              why=("why", "last")).reset_index().sort_values("first")
            bans["first"], bans["last"] = bans["first"].dt.date, bans["last"].dt.date
        cards.append(f"<div class='card'><h2>{_e(res.market)} — surveillance bans & kill-switch events</h2>"
                     + table(bans, {"times": "d"}) + "</div>")
        tr = res.trades.tail(30).iloc[::-1].copy()
        if not tr.empty:
            tr["date"] = tr["date"].dt.date
        cards.append(f"<div class='card'><h2>{_e(res.market)} — last 30 trades</h2>"
                     + table(tr, {"qty": ",.0f", "price": ",.2f"}) + "</div>")
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page("FundForge — backtest report", f"Generated {datetime.now():%Y-%m-%d %H:%M}", "".join(cards)),
                   encoding="utf-8")
    return out


def live_report(store, cfg, path: str | Path) -> Path:
    mode = cfg.get("mode", "paper")
    cards = []
    kill = store.kv_get("kill_switch", False)
    status = [("Mode", mode.upper()), ("Global kill switch", "ON" if kill else "off"),
              ("Last heartbeat", str(store.kv_get("heartbeat", "never"))[:19])]
    cards.append(f"<div class='card {'crit' if kill else ''}'><h2>System status</h2>{kpis(status)}</div>")
    for m in cfg.enabled_markets():
        eq = store.equity_curve(m)
        killed = store.kv_get(f"kill:{m}", False)
        body = ""
        if not eq.empty:
            eq["ts"] = pd.to_datetime(eq["ts"])
            e = eq.set_index("ts")["equity"]
            bmk = eq.set_index("ts")["benchmark"]
            series = {"Portfolio": e}
            if bmk.notna().sum() > 1:
                series["Benchmark (same start)"] = bmk / bmk.dropna().iloc[0] * e.iloc[0]
            ret = e.iloc[-1] / e.iloc[0] - 1
            dd = float((e / e.cummax() - 1).min())
            body += kpis([("Equity", f"{e.iloc[-1]:,.0f} {cfg.market(m).get('currency', '')}"),
                          ("Return since start", _p(ret)), ("Max drawdown", _p(dd)),
                          ("Kill switch", "ON" if killed else "off"),
                          ("Last rebalance", str(store.kv_get(f"last_rebalance:{m}", "never")))])
            body += svg_lines(series)
        pos = store.query_df("SELECT ticker, qty, avg_price, updated FROM positions WHERE market=? ORDER BY ticker", (m,))
        body += "<h2 style='margin-top:14px'>Positions</h2>" + table(pos, {"qty": ",.2f", "avg_price": ",.2f"})
        cards.append(f"<div class='card {'crit' if killed else ''}'><h2>{_e(m)}</h2>{body}</div>")
        sig = store.query_df("SELECT * FROM signals WHERE market=? AND ts=(SELECT MAX(ts) FROM signals WHERE market=?) "
                             "ORDER BY combined DESC", (m, m))
        if not sig.empty:
            sig = sig[["ticker", "ml", "sentiment", "manipulation", "combined", "target_weight", "flags"]]
        cards.append(f"<div class='card'><h2>{_e(m)} — latest signal table</h2>"
                     + table(sig, {"ml": ".3f", "sentiment": ".2f", "manipulation": ".2f", "combined": ".3f",
                                   "target_weight": ".1%"}, max_rows=25) + "</div>")
    orders = store.query_df("SELECT ts, market, ticker, side, qty, price, status, reason FROM orders ORDER BY id DESC LIMIT 40")
    cards.append("<div class='card'><h2>Recent orders (including rejected)</h2>"
                 + table(orders, {"qty": ",.2f", "price": ",.2f"}) + "</div>")
    flags = store.query_df("SELECT ts, market, ticker, score, reasons FROM flags ORDER BY ts DESC LIMIT 25")
    cards.append("<div class='card'><h2>Manipulation flags</h2>" + table(flags, {"score": ".2f"}) + "</div>")
    alerts = store.query_df("SELECT ts, level, market, message FROM alerts ORDER BY id DESC LIMIT 25")
    cards.append("<div class='card'><h2>Alerts</h2>" + table(alerts) + "</div>")
    news = store.query_df("SELECT published, market, ticker, title, sentiment, promo FROM news ORDER BY published DESC LIMIT 30")
    cards.append("<div class='card'><h2>Latest headlines</h2>" + table(news, {"sentiment": "+.2f", "promo": ".2f"}) + "</div>")
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page("FundForge — live dashboard", f"Mode: {mode} · generated {datetime.now():%Y-%m-%d %H:%M}",
                        "".join(cards)), encoding="utf-8")
    return out
