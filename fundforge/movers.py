"""`movers`: every US and Indian share that suddenly takes off, also the ones the bot does not trade. Watch only: it never buys.

Rules fixed on 27 Dec 2026, before the first run. A share is listed when over the last 5 trading days it rose at least 40% (US) or 25%
(India) AND its busiest of those days had at least 3 times its usual volume AND at least $5 million (US) or Rs 10 crore (India) changed hands
that day. Each listed share is remembered at the closing price of that day, so the list shows what buying it at that close would have made so far.

`movers-test`: the same kind of jump in 11 years of prices of about 600 US and 200 Indian companies. Buy at the next morning's opening
price, sell after 1 day, 1 week or 1 month. After costs, against the index.
"""
from __future__ import annotations

import json
import logging
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)
RULE = {"US": {"rise": .40, "busy": 3.0, "value": 5e6, "cur": "$", "min": .20}, "NSE": {"rise": .25, "busy": 3.0, "value": 1e8, "cur": "Rs ", "min": 5.0}}
NAME = {"US": "US", "NSE": "India"}
HOLDS = ((1, "1 day"), (5, "1 week"), (21, "1 month"))


def measure(d: pd.DataFrame, r: dict) -> dict | None:
    """d: daily open/high/low/close/volume of one share, newest last. The facts of its jump, or None if it did not take off."""
    d = d.dropna(subset=["close"])
    if len(d) < 20:
        return None
    c, v = d["close"].to_numpy(float), d["volume"].fillna(0).to_numpy(float)
    rise, usual = c[-1] / c[-6] - 1, np.median(v[-31:-5])
    if usual <= 0 or c[-1] < r["min"] or rise < r["rise"]:
        return None
    last5 = v[-5:]; k = int(last5.argmax()); busy = last5[k] / usual; value = last5[k] * c[-5:][k]
    if busy < r["busy"] or value < r["value"]:
        return None
    return {"day": f"{d.index[-1]:%Y-%m-%d}", "price": float(c[-1]), "before": float(c[-6]), "rise": float(rise), "busy": float(busy),
            "value": float(value), "top": float(np.nanmax(d["high"].to_numpy(float)))}


def candidates(m: str) -> dict[str, str]:
    """{ticker: name}: the day's biggest risers and the most traded cheap and small shares, from Yahoo's whole-market screen."""
    import yfinance as yf
    Q = yf.EquityQuery
    ex = ["NMS", "NGM", "NCM", "NYQ", "ASE"] if m == "US" else ["NSI"]
    base = [Q("eq", ["region", "us" if m == "US" else "in"]), Q("is-in", ["exchange", *ex]), Q("gte", ["intradayprice", RULE[m]["min"]]),
            Q("gt", ["dayvolume", 200_000 if m == "US" else 50_000])]
    out: dict[str, str] = {}
    for extra, field in (([Q("gt", ["percentchange", 4])], "percentchange"), ([], "dayvolume")):
        for off in (0, 250):
            r = yf.screen(Q("and", base + extra), offset=off, size=250, sortField=field, sortAsc=False) or {}
            got = r.get("quotes") or []
            out.update({q["symbol"]: q.get("shortName") or q.get("longName") or q["symbol"] for q in got if q.get("quoteType", "EQUITY") == "EQUITY"})
            if len(got) < 250:
                break
    return out


def prices(tickers: list[str]) -> dict[str, pd.DataFrame]:
    import yfinance as yf
    out = {}
    for i in range(0, len(tickers), 100):
        d = yf.download(tickers[i:i + 100], period="3mo", interval="1d", auto_adjust=True, group_by="ticker", progress=False, threads=4)
        for s in tickers[i:i + 100]:
            try:
                out[s] = d[s].rename(columns=str.lower).dropna(how="all")
            except KeyError:
                pass
    return out


def headline(name: str, m: str) -> str:
    from .events.live_news import google_headlines
    h = google_headlines({"x": name}, "US" if m == "US" else "NSE", hours=24 * 7, pause=0)
    return next((x["title"][:140] for x in h if fits(name, x["title"])), "")


def fits(name: str, title: str) -> bool:
    """Google also returns stories about other companies, and plain price pages."""
    t = title.lower()
    return name.replace(",", " ").split()[0].lower() in t and not any(k in t for k in ("stock price, news", "live chart", "prediction market"))


def update(m: str, book: list[dict], names: dict[str, str], px: dict[str, pd.DataFrame], news=headline) -> list[dict]:
    """Adds today's take-offs to the book and prices the older ones again. Returns the new ones."""
    new = []
    for s, d in px.items():
        f = measure(d, RULE[m]) if s in names and "jsw" not in s.lower() else None
        if f and not any(b["ticker"] == s and (date.fromisoformat(f["day"]) - date.fromisoformat(b["day"])).days < 30 for b in book):
            new.append({"market": m, "ticker": s, "name": names[s], **f, "now": f["price"], "news": ""})
    new.sort(key=lambda b: -b["value"])
    for b in new[:12]:
        try:
            b["news"] = news(b["name"], m)
        except Exception as e:
            log.warning("movers: no headline for %s: %s", b["ticker"], e)
    for b in book:
        d = px.get(b["ticker"])
        if b["market"] == m and d is not None and len(d.dropna(subset=["close"])):
            c = d["close"].dropna(); b["now"] = float(c.iloc[-1]); b["top_after"] = float(d["high"][d.index > b["day"]].max()) if (d.index > b["day"]).any() else None
    book.extend(new)
    return new


def render(book: list[dict], notes: list[str], now: datetime) -> str:
    L = ["=== movers: shares that suddenly took off (watch only, nothing is bought) ===", f"updated {now:%d %b %H:%M} IST",
         "listed: up 40% (US) or 25% (India) in 5 days, with 3 times the usual volume", ""]
    for m in ("US", "NSE"):
        r, rows = RULE[m], [b for b in book if b["market"] == m]
        if not rows:
            L += [f"{NAME[m]}: none so far", ""]; continue
        last = max(b["day"] for b in rows)
        n = sum(b["day"] == last for b in rows)
        L.append(f"{NAME[m]}, newest ({last}): {n} shares" + (", the 12 most traded:" if n > 12 else ":"))
        for b in sorted((b for b in rows if b["day"] == last), key=lambda b: -b["value"])[:12]:
            L.append(f"  {b['name']} ({b['ticker']}): {r['cur']}{b['before']:,.2f} -> {r['cur']}{b['price']:,.2f}, {b['rise'] * 100:+.0f}% in 5 days, busiest day {b['busy']:.0f}x normal"
                     + (f", 3-month high {r['cur']}{b['top']:,.2f}" if b["top"] > 1.05 * b["price"] else ""))
            if b["news"] and fits(b["name"], b["news"]):
                L.append(f"     news: {b['news']}")
        old = [b for b in rows if b["day"] < last]
        if old:
            g = np.array([b["now"] / b["price"] - 1 for b in old])
            L.append(f"  bought at the close when listed, {len(old)} older ones: average {g.mean() * 100:+.1f}%, {int((g > 0).sum())} of {len(old)} up")
            L += [f"    {b['day']} {b['ticker']}: {r['cur']}{b['price']:,.2f} -> {r['cur']}{b['now']:,.2f} ({(b['now'] / b['price'] - 1) * 100:+.0f}%)" for b in sorted(old, key=lambda b: b["day"])[-15:]]
        L.append("")
    return "\n".join(L + [f"note: {n}" for n in notes]) + "\n"


def cmd_movers(cfg, args) -> None:
    from zoneinfo import ZoneInfo
    f = Path("data/movers.json"); book = json.loads(f.read_text()) if f.exists() else []; notes = []
    for m in ("US", "NSE"):
        try:
            names = candidates(m)
            open_ = [b["ticker"] for b in book if b["market"] == m and (date.today() - date.fromisoformat(b["day"])).days < 60]
            px = prices(sorted(set(names) | set(open_)))
            if not names or not px:
                raise RuntimeError("no list or no prices")
            update(m, book, names, px); notes.append(f"{NAME[m]}: looked at {len(px)} shares")
        except Exception as e:
            notes.append(f"{NAME[m]}: NOT CHECKED ({type(e).__name__}: {str(e)[:120]})")
    f.parent.mkdir(exist_ok=True); f.write_text(json.dumps(book))
    txt = render(book, notes, datetime.now(ZoneInfo("Asia/Kolkata"))); Path(args.out).write_text(txt); print(txt)


# ---------------------------------------------------------------- does buying them pay?
def cases(o: np.ndarray, c: np.ndarray, v: np.ndarray, rise: float, value: float, busy: float = 3.0) -> list[tuple[int, int]]:
    """(day, share) of each take-off: 5-day rise, 3 times the usual volume, enough money traded; at most one a month per share."""
    out, last = [], np.full(c.shape[1], -99)
    for i in range(35, len(c) - 1):
        with np.errstate(all="ignore"):
            up = c[i] / c[i - 5] - 1
        for s in np.where(np.isfinite(up) & (up >= rise) & (up < 9))[0]:
            w = v[i - 30:i - 4, s]; u = np.nanmedian(w) if np.isfinite(w).any() else 0
            z = v[i - 4:i + 1, s]
            if u > 0 and np.isfinite(z).any() and np.nanmax(z) >= busy * u and np.nanmax(z * c[i - 4:i + 1, s]) >= value and i - last[s] >= 21:
                out.append((i, int(s))); last[s] = i
    return out


def cmd_movers_test(cfg, args) -> None:
    from .backtest.pattern_lab import market_data
    from .backtest.why_lab import cost, t
    L = ["=== movers-test v1 ===", (__doc__ or "").split("\n\n")[2].strip(), ""]
    for m, pot in (("US", 100.0), ("NSE", 10_000.0)):
        panel, bench, _ = market_data(cfg, m, 11)
        ix, cols = panel["close"].index, panel["close"].columns
        o, c, v = (panel[k].reindex(index=ix, columns=cols).to_numpy(float) for k in ("open", "close", "volume"))
        b = pd.Series(np.asarray(bench, float).ravel() if not isinstance(bench, pd.Series) else bench.reindex(ix).ffill().to_numpy(float), index=ix).to_numpy() if bench is not None else None
        k = cost(m, False, pot) + .002                                     # opening prices of wild shares are dear to trade at
        L.append(f"{NAME[m]}: {len(cols)} shares, {ix[0]:%b %Y} to {ix[-1]:%b %Y}, costs {k * 100:.2f}% a trade")
        for rise in ((.40, .60, 1.0) if m == "US" else (.25, .40, .60)):
            ev = cases(o, c, v, rise, RULE[m]["value"])
            L.append(f"  up {rise * 100:.0f}% or more in 5 days: {len(ev)} cases")
            for h, nm in HOLDS:
                r, x, day = [], [], []
                for i, s in ev:
                    if i + h < len(c) and np.isfinite(o[i + 1, s]) and np.isfinite(c[i + h, s]):
                        q = c[i + h, s] / o[i + 1, s] - 1 - k; r.append(q); day.append(ix[i])
                        x.append(q - (b[i + h] / b[i] - 1) if b is not None and np.isfinite(b[i + h]) and np.isfinite(b[i]) else np.nan)
                if len(r) < 5:
                    L.append(f"    {nm:<8} too few cases"); continue
                r, x = np.array(r), np.array(x); g = pd.Series(x, index=pd.DatetimeIndex(day)).groupby(pd.Grouper(freq="W")).mean().dropna()
                best = np.sort(r)[::-1]
                L.append(f"    {nm:<8} made money {np.mean(r > 0) * 100:>3.0f}%   average {r.mean() * 100:+6.1f}%   middle {np.median(r) * 100:+6.1f}%   against the index {np.nanmean(x) * 100:+6.1f}%"
                         f"   luck test {t(g.to_numpy()):+.1f}   worst {r.min() * 100:+.0f}%   best {r.max() * 100:+.0f}%   without the 3 best {best[3:].mean() * 100:+.1f}%")
            for y in ([] if rise != (.40 if m == "US" else .25) else sorted({ix[i].year for i, _ in ev})):
                q = [c[i + 5, s] / o[i + 1, s] - 1 - k for i, s in ev if ix[i].year == y and i + 5 < len(c) and np.isfinite(c[i + 5, s]) and np.isfinite(o[i + 1, s])]
                if q: L.append(f"      {y}: {len(q)} cases, 1 week {np.mean(q) * 100:+.1f}%")
        L.append("")
        Path(args.out).write_text("\n".join(L) + "\n")
    L.append("done"); Path(args.out).write_text("\n".join(L) + "\n"); print("\n".join(L))
