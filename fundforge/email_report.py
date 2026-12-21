"""Daily email: money first. Value, profit/loss today and since the start, against the index,
what is held and what was traded. Nothing else.

Built for email clients: tables + inline styles only (Gmail strips <style> blocks and scripts),
600 px wide, readable on a phone.
"""
from __future__ import annotations

import html
import json
from pathlib import Path

SYM = {"INR": "₹", "USD": "$", "HKD": "HK$"}
MARKET_NAME = {"NSE": "India", "US": "United States", "HK": "Hong Kong"}
INDEX_NAME = {"NSE": "NIFTY 50", "US": "S&P 500", "HK": "Hang Seng"}
GREEN, RED, GREY, INK, LINE, BG = "#0a7d32", "#c62828", "#6b7280", "#111827", "#e5e7eb", "#f3f4f6"
FONT = "-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,Helvetica,Arial,sans-serif"


def _num(x) -> float | None:
    try:
        return None if x is None else float(x)
    except (TypeError, ValueError):
        return None


def money(x, cur: str, sign: bool = False, dec: int | None = None) -> str:
    x = _num(x)
    if x is None:
        return "—"
    s = SYM.get(cur, cur + " ")
    d = dec if dec is not None else (0 if abs(x) >= 10_000 else 2)
    pre = ("+" if x > 0 else "−" if x < 0 else "") if sign else ("−" if x < 0 else "")
    return f"{pre}{s}{abs(x):,.{d}f}"


def pct(x, sign: bool = True) -> str:
    x = _num(x)
    if x is None:
        return "—"
    pre = ("+" if x > 0 else "−" if x < 0 else "") if sign else ("−" if x < 0 else "")
    return f"{pre}{abs(x) * 100:.2f}%"


def _col(x) -> str:
    x = _num(x) or 0.0
    return GREEN if x > 0 else RED if x < 0 else GREY


def _e(s) -> str:
    return html.escape(str(s if s is not None else ""))


def _stock_name(p: dict) -> str:
    name = str(p.get("name") or p.get("ticker") or "")
    for suf in (" Limited", " Ltd.", " Ltd", " Inc.", " Inc", " Corporation", " Corp.", " Corp",
                " and Special Economic Zone", " Co.", " plc", " Holdings"):
        name = name.replace(suf, "")
    return name.strip()[:28]


def _vs_index(s: dict) -> str:
    b = _num(s.get("bench_day_pct"))
    if b is None:
        return f"<span style='color:{GREY}'>{INDEX_NAME.get(s['market'], 'index')}: —</span>"
    gap = (_num(s.get("day_pct")) or 0) - b
    if abs(gap) < 0.00005:
        verdict = "level with the index"
    else:
        verdict = f"{'ahead of' if gap > 0 else 'behind'} the index by {abs(gap) * 100:.2f} pts"
    return (f"{INDEX_NAME.get(s['market'], 'Index')} {pct(b)} · "
            f"<b style='color:{_col(gap)}'>{verdict}</b>")


def _market_card(s: dict) -> str:
    cur, m = s.get("currency", ""), s["market"]
    eq, cash = _num(s.get("equity")) or 0, _num(s.get("cash")) or 0
    invested = (1 - cash / eq) if eq else 0
    rows = []
    for p in s.get("positions") or []:
        qty, avg, last = _num(p.get("qty")) or 0, _num(p.get("avg_price")) or 0, _num(p.get("last")) or 0
        pnl = (last - avg) * qty
        rows.append(
            f"<tr><td style='padding:6px 0;border-top:1px solid {LINE}'>{_e(_stock_name(p))}"
            f"<div style='color:{GREY};font-size:11px'>{_e(p.get('ticker'))} · {qty:g} @ {money(avg, cur, dec=2)}</div></td>"
            f"<td align='right' style='padding:6px 0;border-top:1px solid {LINE}'>{money(last * qty, cur)}</td>"
            f"<td align='right' style='padding:6px 0;border-top:1px solid {LINE};color:{_col(pnl)}'>"
            f"{money(pnl, cur, sign=True, dec=2)}<div style='font-size:11px'>{pct(p.get('pnl_pct'))}</div></td></tr>")
    holdings = ("".join(rows) if rows else
                f"<tr><td colspan='3' style='padding:6px 0;color:{GREY};border-top:1px solid {LINE}'>No stocks held</td></tr>")
    trades = []
    for o in s.get("orders") or []:
        if str(o.get("status", "")).lower() not in ("filled", "submitted"):
            continue
        side = str(o.get("side", "")).upper()
        chip = GREEN if side == "BUY" else RED
        why = " · news alarm" if "news shock" in str(o.get("reason", "")) else ""
        trades.append(f"<span style='display:inline-block;margin:2px 6px 2px 0;padding:2px 6px;border-radius:4px;"
                      f"background:{BG};font-size:12px'><b style='color:{chip}'>{side}</b> "
                      f"{_num(o.get('qty')) or 0:g} {_e(o.get('ticker'))} @ {money(o.get('price'), cur, dec=2)}{why}</span>")
    return f"""
<tr><td style='padding:0 0 14px 0'>
 <table width='100%' cellpadding='0' cellspacing='0' style='background:#fff;border:1px solid {LINE};border-radius:10px'>
  <tr><td style='padding:14px 16px 4px 16px'>
   <table width='100%' cellpadding='0' cellspacing='0'><tr>
    <td style='font-size:15px;font-weight:600;color:{INK}'>{_e(MARKET_NAME.get(m, m))}</td>
    <td align='right' style='font-size:20px;font-weight:700;color:{INK}'>{money(eq, cur)}</td></tr>
   <tr><td style='font-size:12px;color:{GREY}'>started with {money(s.get('starting_capital'), cur)}</td>
    <td align='right' style='font-size:14px;color:{_col(s.get("day_pnl"))}'><b>{money(s.get("day_pnl"), cur, sign=True, dec=2)}</b> today ({pct(s.get("day_pct"))})</td></tr>
   </table></td></tr>
  <tr><td style='padding:4px 16px;font-size:12px;color:{INK}'>{_vs_index(s)}</td></tr>
  <tr><td style='padding:2px 16px 8px 16px;font-size:12px;color:{GREY}'>
   Since start <b style='color:{_col(s.get("total_pnl"))}'>{money(s.get("total_pnl"), cur, sign=True, dec=2)} ({pct(s.get("total_pct"))})</b>
   · {invested * 100:.0f}% invested · cash {money(cash, cur)}</td></tr>
  <tr><td style='padding:0 16px 10px 16px'>
   <table width='100%' cellpadding='0' cellspacing='0' style='font-size:13px;color:{INK}'>
    <tr><td style='font-size:11px;color:{GREY};padding-bottom:2px'>HOLDING</td>
     <td align='right' style='font-size:11px;color:{GREY}'>VALUE</td>
     <td align='right' style='font-size:11px;color:{GREY}'>PROFIT / LOSS</td></tr>
    {holdings}
   </table></td></tr>
  {f"<tr><td style='padding:0 16px 12px 16px'><div style='font-size:11px;color:{GREY};margin-bottom:2px'>TRADES</div>{''.join(trades)}</td></tr>" if trades else ""}
 </table></td></tr>"""


def _news_rows(news: list[dict]) -> str:
    if not news:
        return ""
    rows = []
    for s in news:
        cur, m = s.get("currency", ""), s["market"]
        held = ", ".join(_e(p.get("ticker")) for p in s.get("positions") or []) or "nothing held"
        n_tr = len([o for o in s.get("orders") or [] if str(o.get("status", "")).lower() in ("filled", "submitted")])
        rows.append(
            f"<tr><td style='padding:6px 0;border-top:1px solid {LINE}'>{_e(MARKET_NAME.get(m, m))}"
            f"<div style='font-size:11px;color:{GREY}'>{held} · {n_tr} trade{'s' if n_tr != 1 else ''} today</div></td>"
            f"<td align='right' style='padding:6px 0;border-top:1px solid {LINE}'>{money(s.get('equity'), cur)}</td>"
            f"<td align='right' style='padding:6px 0;border-top:1px solid {LINE};color:{_col(s.get('total_pnl'))}'>"
            f"{money(s.get('total_pnl'), cur, sign=True, dec=2)}<div style='font-size:11px'>{pct(s.get('total_pct'))}</div></td></tr>")
    return f"""
<tr><td style='padding:0 0 14px 0'>
 <table width='100%' cellpadding='0' cellspacing='0' style='background:#fff;border:1px solid {LINE};border-radius:10px'>
  <tr><td style='padding:14px 16px 6px 16px;font-size:15px;font-weight:600;color:{INK}'>News trader
   <span style='font-weight:400;font-size:12px;color:{GREY}'> · separate pot, buys on good-news events</span></td></tr>
  <tr><td style='padding:0 16px 12px 16px'>
   <table width='100%' cellpadding='0' cellspacing='0' style='font-size:13px;color:{INK}'>
    <tr><td style='font-size:11px;color:{GREY}'>MARKET</td><td align='right' style='font-size:11px;color:{GREY}'>VALUE</td>
     <td align='right' style='font-size:11px;color:{GREY}'>SINCE START</td></tr>
    {''.join(rows)}
   </table></td></tr>
 </table></td></tr>"""


def total_in_inr(summaries: list[dict], fx: dict | None) -> tuple[float, float, float] | None:
    """(value, today, since start) of all pots in rupees, or None without exchange rates."""
    fx = dict(fx or {})
    fx["INR"] = 1.0
    tot = [0.0, 0.0, 0.0]
    for s in summaries:
        r = _num(fx.get(s.get("currency")))
        if r is None:
            return None
        tot[0] += (_num(s.get("equity")) or 0) * r
        tot[1] += (_num(s.get("day_pnl")) or 0) * r
        tot[2] += (_num(s.get("total_pnl")) or 0) * r
    return tuple(tot)


def render_email(main: list[dict], news: list[dict] | None = None, title: str = "", fx: dict | None = None,
                 log_url: str = "") -> str:
    news = news or []
    hero = ""
    tot = total_in_inr(main + news, fx) if fx else None
    if tot:
        start = tot[0] - tot[2]
        hero = f"""
<tr><td style='padding:0 0 14px 0'>
 <table width='100%' cellpadding='0' cellspacing='0' style='background:{INK};border-radius:10px'>
  <tr><td style='padding:16px;color:#fff'>
   <div style='font-size:12px;color:#9ca3af'>ALL POTS TOGETHER (in rupees)</div>
   <div style='font-size:28px;font-weight:700;margin:2px 0'>{money(tot[0], 'INR')}</div>
   <div style='font-size:14px'><b style='color:{"#4ade80" if tot[1] >= 0 else "#f87171"}'>{money(tot[1], 'INR', sign=True)}</b> today
    · <b style='color:{"#4ade80" if tot[2] >= 0 else "#f87171"}'>{money(tot[2], 'INR', sign=True)} ({pct(tot[2] / start if start else 0)})</b> since start</div>
  </td></tr></table></td></tr>"""
    cards = "".join(_market_card(s) for s in main)
    link = (f"<a href='{_e(log_url)}' style='color:{GREY}'>Full daily log</a> · " if log_url else "")
    return f"""<!doctype html><html><body style='margin:0;padding:0;background:{BG}'>
<table width='100%' cellpadding='0' cellspacing='0' style='background:{BG}'><tr><td align='center' style='padding:16px 8px'>
<table width='600' cellpadding='0' cellspacing='0' style='max-width:600px;width:100%;font-family:{FONT};color:{INK}'>
 <tr><td style='padding:0 2px 12px 2px'>
  <table width='100%' cellpadding='0' cellspacing='0'><tr>
   <td style='font-size:18px;font-weight:700'>FundForge</td>
   <td align='right'><span style='font-size:11px;padding:3px 8px;border-radius:10px;background:#fef3c7;color:#92400e'>PRETEND MONEY</span></td></tr>
   <tr><td colspan='2' style='font-size:13px;color:{GREY}'>{_e(title)}</td></tr></table></td></tr>
 {hero}{cards}{_news_rows(news)}
 <tr><td style='padding:4px 2px;font-size:11px;color:{GREY}'>{link}Paper trading only — no real orders are placed.</td></tr>
</table></td></tr></table></body></html>"""


def subject_line(main: list[dict], title: str) -> str:
    parts = [f"{MARKET_NAME.get(s['market'], s['market'])} {pct(s.get('day_pct'))}" for s in main]
    return f"FundForge {title}: " + " · ".join(parts)


def cmd_email_render(cfg, args) -> None:
    def load(paths):
        out = []
        for p in paths or []:
            d = json.loads(Path(p).read_text())
            out += d if isinstance(d, list) else [d]
        return out
    main, news = load(args.main), load(args.news)
    fx = json.loads(args.fx) if args.fx else None
    Path(args.out).write_text(render_email(main, news, args.title, fx, args.log_url), encoding="utf-8")
    print(subject_line(main, args.title))
