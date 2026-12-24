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


def _indian(n: float, d: int) -> str:
    """12345678.9 -> 1,23,45,678.90 (lakh / crore grouping)."""
    txt = f"{n:.{d}f}"
    whole, _, frac = txt.partition(".")
    if len(whole) > 3:
        head, tail = whole[:-3], whole[-3:]
        parts = []
        while len(head) > 2:
            parts.insert(0, head[-2:])
            head = head[:-2]
        if head:
            parts.insert(0, head)
        whole = ",".join(parts + [tail])
    return whole + ("." + frac if frac else "")


def money(x, cur: str, sign: bool = False, dec: int | None = None) -> str:
    x = _num(x)
    if x is None:
        return "—"
    s = SYM.get(cur, cur + " ")
    d = dec if dec is not None else (0 if abs(x) >= 10_000 else 2)
    pre = ("+" if x > 0 else "−" if x < 0 else "") if sign else ("−" if x < 0 else "")
    body = _indian(abs(x), d) if cur == "INR" else f"{abs(x):,.{d}f}"
    return f"{pre}{s}{body}"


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


def _why(s: dict) -> str:
    """Profit since the start = what the shares did + what trading cost; and the index for comparison."""
    w = s.get("why") or {}
    if not w.get("orders"):
        return ""
    cur = s.get("currency", "")
    m = lambda x: f"<b style='color:{_col(x)}'>{money(x, cur, sign=True, dec=2)}</b>"
    idx = (f" · same money in the index {m(w['index_would_be'])}" if w.get("index_would_be") is not None else "")
    return f"<br>Shares {m(w.get('shares'))} · fees and trading costs {m(w.get('costs'))}{idx}"


def _when(day, latest) -> str:
    """'today', or 'Mon 21 Dec' for a market whose newest close is an earlier day than the report."""
    if not day or not latest or str(day) == str(latest):
        return "today"
    from datetime import date
    d = date.fromisoformat(str(day))
    return f"{d:%a} {d.day} {d:%b}"


def _market_card(s: dict, latest: str | None = None, tests: bool = True) -> str:
    when = _when(s.get("day"), latest)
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
    <td align='right' style='font-size:14px;color:{_col(s.get("day_pnl"))}'><b>{money(s.get("day_pnl"), cur, sign=True, dec=2)}</b> {when} ({pct(s.get("day_pct"))})</td></tr>
   </table></td></tr>
  <tr><td style='padding:4px 16px;font-size:12px;color:{INK}'>{_vs_index(s)}</td></tr>
  <tr><td style='padding:2px 16px 8px 16px;font-size:12px;color:{GREY}'>
   Since start <b style='color:{_col(s.get("total_pnl"))}'>{money(s.get("total_pnl"), cur, sign=True, dec=2)} ({pct(s.get("total_pct"))})</b>
   · {invested * 100:.0f}% invested · cash {money(cash, cur)}{_why(s)}{_picker(s)}</td></tr>
  <tr><td style='padding:0 16px 10px 16px'>
   <table width='100%' cellpadding='0' cellspacing='0' style='font-size:13px;color:{INK}'>
    <tr><td style='font-size:11px;color:{GREY};padding-bottom:2px'>HOLDING</td>
     <td align='right' style='font-size:11px;color:{GREY}'>VALUE</td>
     <td align='right' style='font-size:11px;color:{GREY}'>PROFIT / LOSS</td></tr>
    {holdings}
   </table></td></tr>
  {f"<tr><td style='padding:0 16px 12px 16px'><div style='font-size:11px;color:{GREY};margin-bottom:2px'>TRADES</div>{''.join(trades)}</td></tr>" if trades else ""}
  {_shadow_row(s) if tests else ""}
 </table></td></tr>"""


SHADOW_NAME = {"momentum_nse": "Momentum (steady risers)", "vol252+consist12": "Jumpy stocks that rose most months"}


PICKER = {"momentum_nse": "momentum", "ai_monthly": "AI (monthly)", "ai_daily": "AI model"}
CONTROL = {"trend": "trend filter", "vol": "risk control", "brake": "market brake", "plain": "always invested"}


def _picker(s: dict) -> str:
    p = s.get("picker") or {}
    if not p:
        return ""
    pat = str(p.get("pattern") or "")
    if pat.startswith("fund:") or pat == "funds":
        what = "index fund" if pat != "funds" else "mix of 3 funds (NIFTY 50, Next 50, gold)"
        if p.get("from"):
            return f"<br>Holds: {_e(p.get('was') or 'stocks')} until {_e(p['from'])}, then {what}"
        return f"<br>Holds: {what}"
    return (f"<br>Picks by: {_e(PICKER.get(pat, pat))}"
            f" + {_e(CONTROL.get(p.get('risk_control'), p.get('risk_control')))}")


def _shadow_row(s: dict) -> str:
    sh = s.get("pattern_shadow") or []
    if isinstance(sh, dict):
        sh = [sh]
    bo = s.get("bounce_shadow") or {}
    if not sh and not bo:
        return ""
    extra = ""
    if bo:
        wait = f", holding since {_e(bo['waiting'])}" if bo.get("waiting") else ""
        extra = (f"<div>Index bounce after a -2% day: {bo.get('trades', 0)} trades since {_e(bo.get('since'))} "
                 f"<b style='color:{_col(bo.get('total_pct'))}'>{pct(bo.get('total_pct'))}</b>{wait}</div>")
    lines = extra + "".join(
        f"<div>{_e(SHADOW_NAME.get(x.get('pattern'), x.get('pattern')))}: top 10 since {_e(x.get('since'))} "
        f"<b style='color:{_col(x.get('return_pct'))}'>{pct(x.get('return_pct'))}</b> "
        f"(index {pct(x.get('index_pct'))})</div>" for x in sh)
    return (f"<tr><td style='padding:0 16px 12px 16px;font-size:12px;color:{GREY}'>"
            f"<div style='font-size:11px;margin-bottom:2px'>SIDE TESTS, NO MONEY</div>{lines}</td></tr>")


def _news_rows(news: list[dict], latest: str | None = None) -> str:
    if not news:
        return ""
    rows = []
    for s in news:
        cur, m = s.get("currency", ""), s["market"]
        held = ", ".join(_e(p.get("ticker")) for p in s.get("positions") or []) or "nothing held"
        n_tr = len([o for o in s.get("orders") or [] if str(o.get("status", "")).lower() in ("filled", "submitted")])
        rows.append(
            f"<tr><td style='padding:6px 0;border-top:1px solid {LINE}'>{_e(MARKET_NAME.get(m, m))}"
            f"<div style='font-size:11px;color:{GREY}'>{held} · {n_tr} trade{'s' if n_tr != 1 else ''} {_when(s.get('day'), latest)}</div></td>"
            f"<td align='right' style='padding:6px 0;border-top:1px solid {LINE}'>{money(s.get('equity'), cur)}</td>"
            f"<td align='right' style='padding:6px 0;border-top:1px solid {LINE};color:{_col(s.get('total_pnl'))}'>"
            f"{money(s.get('total_pnl'), cur, sign=True, dec=2)}<div style='font-size:11px'>{pct(s.get('total_pct'))}</div></td></tr>")
    return f"""
<tr><td style='padding:0 0 14px 0'>
 <table width='100%' cellpadding='0' cellspacing='0' style='background:#fff;border:1px solid {LINE};border-radius:10px'>
  <tr><td style='padding:14px 16px 6px 16px;font-size:15px;font-weight:600;color:{INK}'>News trader
   <span style='font-weight:400;font-size:12px;color:{GREY}'> · separate pot, idle money waits in the index fund</span></td></tr>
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


FLAG = {"NSE": "🇮🇳", "US": "🇺🇸", "HK": "🇭🇰"}


def _summary_table(main: list[dict], news: list[dict], fx: dict | None) -> str:
    """Net result first, then a plain 'profit by country' table (rupees where a rate is known)."""
    fx = dict(fx or {})
    fx["INR"] = 1.0
    td = f"padding:7px 4px;border-top:1px solid {LINE};font-size:13px"
    rows, start_tot, now_tot, ok = [], 0.0, 0.0, True
    for s in main:
        cur, m = s.get("currency", ""), s["market"]
        r = _num(fx.get(cur))
        cap, eq = _num(s.get("starting_capital")) or 0, _num(s.get("equity")) or 0
        pnl = eq - cap
        in_inr = f"<div style='font-size:11px;color:{GREY}'>≈ {money(cap * r, 'INR', dec=0)}</div>" if r and cur != "INR" else ""
        pnl_txt = money(pnl * r, "INR", sign=True, dec=0 if abs(pnl * r) >= 100 else 2) if r else money(pnl, cur, sign=True)
        note = ""
        if not s.get("positions") and not s.get("orders"):
            note = f"<div style='font-size:11px;color:{GREY}'>not started yet</div>"
        rows.append(f"<tr><td style='{td}'>{FLAG.get(m, '')} {_e(MARKET_NAME.get(m, m))}{note}</td>"
                    f"<td align='right' style='{td}'>{money(cap, cur, dec=0)}{in_inr}</td>"
                    f"<td align='right' style='{td}'>{money(eq, cur, dec=2 if eq < 100000 else 0)}</td>"
                    f"<td align='right' style='{td};color:{_col(pnl)}'><b>{pnl_txt}</b>"
                    f"<div style='font-size:11px'>{pct(pnl / cap if cap else 0)}</div></td></tr>")
        if r:
            start_tot += cap * r
            now_tot += eq * r
        else:
            ok = False
    net = now_tot - start_tot
    news_net = None
    if news:
        nn = [((_num(x.get("equity")) or 0) - (_num(x.get("starting_capital")) or 0)) * (_num(fx.get(x.get("currency"))) or 0)
              for x in news]
        news_net = sum(nn)
    total_row = ""
    if ok and main:
        total_row = (f"<tr><td style='{td};font-weight:700'>Total</td>"
                     f"<td align='right' style='{td};font-weight:700'>{money(start_tot, 'INR', dec=0)}</td>"
                     f"<td align='right' style='{td};font-weight:700'>{money(now_tot, 'INR', dec=0)}</td>"
                     f"<td align='right' style='{td};font-weight:700;color:{_col(net)}'>{money(net, 'INR', sign=True, dec=0 if abs(net) >= 100 else 2)}"
                     f"<div style='font-size:11px'>{pct(net / start_tot if start_tot else 0)}</div></td></tr>")
    all_net = net + (news_net or 0)
    hero_num = money(all_net, "INR", sign=True, dec=0 if abs(all_net) >= 100 else 2) if ok else "—"
    news_line = ""
    if news_net is not None:
        news_line = (f"<div style='font-size:12px;color:#d1d5db;margin-top:2px'>Main bot {money(net, 'INR', sign=True, dec=0 if abs(net) >= 100 else 2)}"
                     f" · News trader {money(news_net, 'INR', sign=True, dec=0 if abs(news_net) >= 100 else 2)}</div>")
    rates = " · ".join(f"{SYM.get(c, c)}1 = ₹{v:.2f}" for c, v in fx.items() if c != "INR")
    return f"""
<tr><td style='padding:0 0 14px 0'>
 <table width='100%' cellpadding='0' cellspacing='0' style='background:{INK};border-radius:10px'>
  <tr><td style='padding:16px;color:#fff'>
   <div style='font-size:12px;color:#9ca3af'>NET PROFIT / LOSS SO FAR</div>
   <div style='font-size:30px;font-weight:700;margin:2px 0;color:{"#4ade80" if all_net > 0 else "#f87171" if all_net < 0 else "#fff"}'>{hero_num}</div>
   {news_line}
  </td></tr></table></td></tr>
<tr><td style='padding:0 0 14px 0'>
 <table width='100%' cellpadding='0' cellspacing='0' style='background:#fff;border:1px solid {LINE};border-radius:10px'>
  <tr><td style='padding:14px 16px 4px 16px;font-size:15px;font-weight:600;color:{INK}'>Profit by country <span style='font-weight:400;font-size:12px;color:{GREY}'>· main bot</span></td></tr>
  <tr><td style='padding:0 12px 10px 12px'>
   <table width='100%' cellpadding='0' cellspacing='0' style='color:{INK}'>
    <tr><td style='font-size:11px;color:{GREY};padding:0 4px'>COUNTRY</td><td align='right' style='font-size:11px;color:{GREY};padding:0 4px'>STARTED</td>
     <td align='right' style='font-size:11px;color:{GREY};padding:0 4px'>NOW</td><td align='right' style='font-size:11px;color:{GREY};padding:0 4px'>PROFIT / LOSS</td></tr>
    {''.join(rows)}{total_row}
   </table>
   <div style='font-size:11px;color:{GREY};padding:6px 4px 0 4px'>{('Rupee totals at ' + rates) if rates else ''}</div>
  </td></tr></table></td></tr>"""


def render_email(main: list[dict], news: list[dict] | None = None, title: str = "", fx: dict | None = None,
                 log_url: str = "", notes: list[str] | None = None, tests: bool = True) -> str:
    news = news or []
    latest = max((str(s.get("day")) for s in main + news if s.get("day")), default=None)
    hero = _summary_table(main, news, fx)
    cards = "".join(_market_card(s, latest, tests) for s in main)
    lines = "".join(f"<div style='padding:2px 0'>{_e(n)}</div>" for n in notes or [])
    note = (f"<tr><td style='padding:0 0 14px 0'><table width='100%' cellpadding='0' cellspacing='0' style='background:#fffbeb;"
            f"border:1px solid #fde68a;border-radius:10px'><tr><td style='padding:10px 16px;font-size:12px;color:#78350f'>"
            f"{lines}</td></tr></table></td></tr>") if lines else ""
    link = (f"<a href='{_e(log_url)}' style='color:{GREY}'>Full daily log</a> · " if log_url else "")
    return f"""<!doctype html><html><body style='margin:0;padding:0;background:{BG}'>
<table width='100%' cellpadding='0' cellspacing='0' style='background:{BG}'><tr><td align='center' style='padding:16px 8px'>
<table width='600' cellpadding='0' cellspacing='0' style='max-width:600px;width:100%;font-family:{FONT};color:{INK}'>
 <tr><td style='padding:0 2px 12px 2px'>
  <table width='100%' cellpadding='0' cellspacing='0'><tr>
   <td style='font-size:18px;font-weight:700'>FundForge</td>
   <td align='right'><span style='font-size:11px;padding:3px 8px;border-radius:10px;background:#fef3c7;color:#92400e'>PRETEND MONEY</span></td></tr>
   <tr><td colspan='2' style='font-size:13px;color:{GREY}'>{_e(title)}</td></tr></table></td></tr>
 {hero}{note}{cards}{_news_rows(news, latest)}
 <tr><td style='padding:4px 2px;font-size:11px;color:{GREY}'>{link}Paper trading only — no real orders are placed.</td></tr>
</table></td></tr></table></body></html>"""


def subject_line(main: list[dict], title: str) -> str:
    latest = max((str(s.get("day")) for s in main if s.get("day")), default=None)
    parts = [f"{MARKET_NAME.get(s['market'], s['market'])} {pct(s.get('day_pct'))}"
             + ("" if _when(s.get("day"), latest) == "today" else f" ({_when(s.get('day'), latest).split()[0]})") for s in main]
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
    Path(args.out).write_text(render_email(main, news, args.title, fx, args.log_url, args.note, args.tests), encoding="utf-8")
    print(subject_line(main, args.title))
