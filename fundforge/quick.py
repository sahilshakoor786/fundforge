#!/usr/bin/env python3
"""The quick trader: looks at live prices every minute, buys and sells the same day, never holds overnight. PRETEND MONEY ONLY.

    python3 quick.py lab     test every quick rule on past prices, after costs (reports/quick_lab.txt)
    python3 quick.py fastlab  the same for trading every minute (reports/quick_fast.txt)
    python3 quick.py run     trade the best one live with pretend money (reports/quick.txt); runs as a service

The test and the live trader use the same code: a rule sees the 5-minute bars that are finished, nothing later, and trades at
the next price. Only what comes with Python is used, so it stays small on the 1 GB server. There is no broker in this file.
"""
import json
import math
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

MARKETS = {
    "US": dict(tz="America/New_York", open=570, close=960, cur="$", cash=100.0, whole=False, bench="SPY", slip=0.0001,
               shares=["SPY", "QQQ", "NVDA", "TSLA", "AAPL", "AMZN"]),
    # since 3 Aug 2026 the big shares stop normal trading at 15:15 and Zerodha closes day trades at 15:12, so out by 15:09
    "INDIA": dict(tz="Asia/Kolkata", open=555, close=915, cur="Rs ", cash=10_000.0, whole=True, bench="NIFTYBEES.NS", slip=0.0002,
                  shares=["NIFTYBEES.NS", "RELIANCE.NS", "HDFCBANK.NS", "ICICIBANK.NS", "SBIN.NS", "INFY.NS"]),
}


MORE = {
    "US": "AAPL MSFT NVDA AMZN GOOGL META AVGO TSLA JPM V UNH XOM LLY ORCL CRM ADBE AMD INTC QCOM TXN MU AMAT TSM NFLX DIS WMT BAC GS CAT GE "
          "BA CVX UBER PLTR ANET COIN MSTR HOOD SMCI MRVL ARM SNOW CRWD PANW SHOP ROKU RIVN SOFI MARA AFRM DDOG NET DKNG CVNA ENPH LULU NKE "
          "SBUX PYPL BABA DELL INTU NOW ABNB F GM CCL DAL UAL PFE MRNA FCX OXY C".split(),
    "INDIA": [x + ".NS" for x in ("RELIANCE TCS HDFCBANK ICICIBANK INFY ITC SBIN BHARTIARTL KOTAKBANK LT AXISBANK MARUTI SUNPHARMA TITAN BAJFINANCE WIPRO "
              "HCLTECH NTPC ONGC TATASTEEL M&M ADANIPORTS COALINDIA TECHM HINDALCO DRREDDY CIPLA EICHERMOT HEROMOTOCO APOLLOHOSP BPCL INDUSINDBK "
              "HAL BEL TRENT DMART TVSMOTOR VEDL TATAPOWER ETERNAL PAYTM IRFC RVNL SUZLON YESBANK PNB BANKBARODA CANBK ADANIENT ADANIGREEN "
              "ADANIPOWER JIOFIN BHEL DLF LUPIN PERSISTENT DIXON POLYCAB INDIGO FEDERALBNK CGPOWER MAZDOCK COCHINSHIP BSE CDSL ANGELONE KALYANKJIL "
              "MOTILALOFS NMDC").split()],
}
SLIP2 = {"US": 0.0003, "INDIA": 0.0004}                  # livelier shares cost more to get in and out of


def fee(m, side, value):
    """US at Alpaca: no commission, about 2 cents of official fees a sale. India same-day: 0.03% (at most Rs 20) + exchange + GST, tax."""
    if m == "US":
        return 0.02 if side == "SELL" else 0.0
    b = min(20.0, 0.0003 * value) + 0.0000307 * value
    return b * 1.18 + (0.00025 if side == "SELL" else 0.00003) * value


# ---------------------------------------------------------------- prices
def fetch(sym, rng, bar=5):
    u = f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(sym)}?range={rng}&interval={bar}m&includePrePost=false"
    with urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"}), timeout=30) as r:
        return json.load(r)["chart"]["result"][0]


def to_days(res, m, bar=5, upto=None):
    """{date: [(minute of day, o, h, l, c, v), ...]}, finished regular-session bars only."""
    tz, days, q = ZoneInfo(MARKETS[m]["tz"]), {}, res["indicators"]["quote"][0]
    for i, ts in enumerate(res.get("timestamp") or []):
        o, h, lo, c, v = (q[k][i] for k in ("open", "high", "low", "close", "volume"))
        t = datetime.fromtimestamp(ts, tz); mi = t.hour * 60 + t.minute
        if None in (o, h, lo, c) or ts % 60 or (mi - MARKETS[m]["open"]) % bar or not MARKETS[m]["open"] <= mi < MARKETS[m].get("full", MARKETS[m]["close"]):
            continue
        if upto and ts + bar * 60 > upto:
            continue
        days.setdefault(f"{t:%F}", []).append((mi, o, h, lo, c, v or 0))
    return days


FIRST = {k["open"] for k in MARKETS.values()}


def prepare(days, bar=5):
    """Adds what the rules look at. Every value at bar i uses bars up to i only."""
    out, prev, past, ef, es, el, gains = [], None, [], None, None, None, []
    for d in sorted(days):
        b = days[d]
        x = dict(day=d, v0=b[0][5] if b and b[0][0] in FIRST else None, mi=[r[0] for r in b], o=[r[1] for r in b], h=[r[2] for r in b], l=[r[3] for r in b], c=[r[4] for r in b],
                 prev=prev, vwap=[], up=[], ef=[], es=[], el=[], rsi=[])
        pv = vv = 0.0
        for i, (mi, o, h, lo, c, v) in enumerate(b):
            pv += (h + lo + c) / 3 * max(v, 1); vv += max(v, 1); x["vwap"].append(pv / vv)
            sig = [p[mi] for p in past[-14:] if mi in p]
            x["up"].append(max(b[0][1], prev or b[0][1]) * (1 + sum(sig) / len(sig)) if len(sig) >= 8 else math.inf)
            last = b[i - 1][4] if i else (prev or o)
            ef = c if ef is None else ef + (c - ef) * 2 / 10
            es = c if es is None else es + (c - es) * 2 / 22
            el = c if el is None else el + (c - el) * 2 / 49
            x["ef"].append(ef); x["es"].append(es); x["el"].append(el)
            gains = (gains + [c - last])[-2:]
            up, dn = sum(g for g in gains if g > 0), -sum(g for g in gains if g < 0)
            x["rsi"].append(100 * up / (up + dn) if up + dn else 50.0)
        if b:
            past.append({r[0]: abs(r[4] / b[0][1] - 1) for r in b}); prev = b[-1][4]
            out.append(x)
    return out


# ---------------------------------------------------------------- rules: (day, bar i, holding now, bars held, bar minutes, close) -> hold?
def _orb(minutes):
    def f(x, i, on, n, bar, close):
        k = max(1, minutes // bar)
        if i < k: return False
        hi, lo = max(x["h"][:k]), min(x["l"][:k])
        return x["c"][i] > ((hi + lo) / 2 if on else hi)
    return f


def _noise(x, i, on, n, bar, close):                       # "Beat the Market" (Zarattini, Aziz, Barbon), long side
    return x["c"][i] > x["up"][i] and x["c"][i] > x["vwap"][i]


def _dip(level, trend):
    def f(x, i, on, n, bar, close):
        if on: return x["rsi"][i] < 60 and n < max(2, 60 // bar)
        return x["rsi"][i] < level and (not trend or x["c"][i] > x["o"][0])
    return f


def _last(x, i, on, n, bar, close):                        # the first half hour decides the last one (Gao and others)
    k = max(1, 30 // bar) - 1
    return bool(x["prev"]) and i > k and x["c"][k] > x["prev"] and x["mi"][i] + bar >= close - 30


RULES = {"breakout of first 30 min": _orb(30), "breakout of first 60 min": _orb(60), "breakout of usual range": _noise,
         "buy sharp dips": _dip(5, False), "buy dips on up days": _dip(10, True),
         "fast trend 9/21": lambda x, i, on, n, bar, close: x["ef"][i] > x["es"][i],
         "slow trend 9/48": lambda x, i, on, n, bar, close: x["ef"][i] > x["el"][i],
         "last half hour": _last, "in at open, out at close": lambda x, i, on, n, bar, close: True}


# ---------------------------------------------------------------- the very fast one: may buy or sell every minute
FAST_SHARES = {"US": ["SPY", "QQQ", "NVDA", "TSLA"], "INDIA": ["RELIANCE.NS", "HDFCBANK.NS", "ICICIBANK.NS", "SBIN.NS"]}
FAST = {"follow the last minute": lambda x, i, on, n, bar, close: x["c"][i] > x["o"][i],
        "against the last minute": lambda x, i, on, n, bar, close: x["c"][i] < x["o"][i],
        "sharp dips, every minute": RULES["buy sharp dips"], "fast trend, every minute": RULES["fast trend 9/21"]}


def day_result(rule, x, bar, close, cost):
    """One share, one day: (return before costs, number of round trips). A decision at bar i trades at the open of bar i+1."""
    r, on, n, trips, buy, last = 1.0, False, 0, 0, 0.0, len(x["c"]) - 1
    for i in range(last):
        w = rule(x, i, on, n, bar, close)
        if w and not on:
            on, n, buy, trips = True, 0, x["o"][i + 1], trips + 1
        elif on and not w:
            r *= x["o"][i + 1] / buy; on = False
        n += on
    if on:
        r *= x["c"][last] / buy
    return r - 1, trips


def round_trip(m, slots=1, slip=None):
    v = MARKETS[m]["cash"] / slots
    return (fee(m, "BUY", v) + fee(m, "SELL", v)) / v + 2 * (MARKETS[m]["slip"] if slip is None else slip)


# ---------------------------------------------------------------- the busiest shares ("Stocks in Play", Zarattini, Barbon, Aziz 2024, long side)
# After the first 5 minutes: which shares trade far more than usual AND rose? Buy a close above that first bar, sell at a stop or the close.
BUSY = {"3 busiest, tight stop": (3, "atr", False), "3 busiest, stop at first low": (3, "low", False), "3 busiest, no stop": (3, None, False),
        "same, tight stop, market up": (3, "atr", True), "same, first low, market up": (3, "low", True), "same, no stop, market up": (3, None, True),
        "the busiest one, first low": (1, "low", False)}


OPENING = {"US": 1, "INDIA": 3}                           # 5-minute bars in the opening range; the price site shows no volume for India's first bar


def opening(b, m):
    """Joins the first bars of a day into one opening bar."""
    n = OPENING[m]
    if n == 1 or len(b) < n or b[0][0] != MARKETS[m]["open"]: return b
    f = b[:n]
    return [(f[0][0], f[0][1], max(r[2] for r in f), min(r[3] for r in f), f[-1][4], sum(r[5] for r in f))] + b[n:]


def known(xs):
    """From the finished days of one share: (usual volume of the first bar, usual daily range), or None if too few days."""
    xs = [x for x in xs if x["prev"] and x["v0"] is not None][-14:]
    if len(xs) < 10: return None
    vol = sum(x["v0"] for x in xs) / len(xs)
    atr = sum(max(max(x["h"]), x["prev"]) - min(min(x["l"]), x["prev"]) for x in xs) / len(xs)
    return (vol, atr) if vol > 0 and atr > 0 else None


def busiest(first, usual, slots, need_up, bench_up):
    """first {share: (o, h, l, c, v) of today's first bar} -> the shares to watch today."""
    if need_up and not bench_up: return []
    r = {s: b[4] / usual[s][0] for s, b in first.items() if usual.get(s) and b[3] > b[0]}
    return sorted((s for s in r if r[s] >= 1.5), key=lambda s: -r[s])[:slots]


def stop_price(kind, buy, low, atr):
    return {"atr": buy - 0.1 * atr, "low": low, None: 0.0}[kind]


def busy_trade(x, kind, atr, close):
    """One watched share, one day -> return before costs, or None if it never broke out."""
    top, n = x["h"][0], len(x["c"])
    i = next((i for i in range(1, n) if x["c"][i] > top), None)
    if i is None or i + 1 >= n or x["mi"][i] > close - 90: return None
    buy = x["o"][i + 1]; stop = stop_price(kind, buy, x["l"][0], atr)
    if buy <= stop: return None
    for j in range(i + 1, n):
        if x["l"][j] <= stop: return (min(stop, x["o"][j]) if j > i + 1 else stop) / buy - 1
    return x["c"][-1] / buy - 1


# ---------------------------------------------------------------- the test
def _t(xs):
    n = len(xs); a = sum(xs) / n; s = math.sqrt(sum((x - a) ** 2 for x in xs) / max(n - 1, 1))
    return a / s * math.sqrt(n) if s else 0.0


def lab(get=fetch, out=Path("reports/quick_lab.txt"), pick=Path("data/quick_rule.json"), wait=time.sleep):
    L = ["=== quick-lab v4 ===", "Buying and selling within one day, on past prices, after costs. Six shares a market, equal money, no overnight holding.",
         "The first 60% of the days is the search, the last 40% is unseen. 'hold' = simply holding the fund day and night.", ""]
    best = {}
    for m, k in MARKETS.items():
        cost = round_trip(m)
        for bar, rng, name in ((60, "730d", "hourly prices, about 2-3 years"), (5, "60d", "5-minute prices, about 60 days")):
            data = {}
            for s in k["shares"]:
                try: data[s] = prepare(to_days(get(s, rng, bar), m, bar), bar)
                except Exception as e: L.append(f"{s}: no prices ({type(e).__name__})")
                wait(1.5)
            dates = sorted({x["day"] for v in data.values() for x in v})[1:]
            if len(dates) < 30: L.append(f"{m} {name}: too little data"); continue
            cut = dates[int(len(dates) * 0.6)]
            bm = {x["day"]: x["c"][-1] / x["prev"] - 1 for x in data.get(k["bench"], []) if x["prev"]}
            L += [f"{m}, {name}: {dates[0]} to {dates[-1]}, one buy and sale costs {cost:.2%}",
                  f"   {'rule':<27}{'trades/day':>11}{'before costs':>14}{'after, search':>15}{'after, unseen':>15}{'luck test':>11}   (per year, simple)"]
            for rname, rule in RULES.items():
                if bar == 60 and "30 min" in rname: continue            # hourly prices can't show it
                per = {}
                for v in data.values():
                    for x in v:
                        if x["day"] >= dates[0] and len(x["c"]) > 3:
                            g, n = day_result(rule, x, bar, k["close"], cost); per.setdefault(x["day"], []).append((g, g - n * cost, n))
                gross = [sum(a for a, _, _ in per[d]) / len(per[d]) for d in sorted(per)]
                net = {d: sum(b for _, b, _ in per[d]) / len(per[d]) for d in per}
                n = sum(c for d in per for _, _, c in per[d]) / sum(len(per[d]) for d in per)
                a, b = [net[d] for d in sorted(net) if d < cut], [net[d] for d in sorted(net) if d >= cut]
                L.append(f"   {rname:<27}{n:>11.1f}{sum(gross) / len(gross) * 250:>14.1%}{sum(a) / len(a) * 250:>15.1%}{sum(b) / len(b) * 250:>15.1%}{_t(b):>11.1f}")
                if bar == 5 and rname != "in at open, out at close":
                    best.setdefault(m, []).append((sum(net.values()) / len(net), rname, sum(b) / len(b), _t(b)))
            h1, h2 = [v for d, v in bm.items() if dates[0] <= d < cut], [v for d, v in bm.items() if d >= cut]
            L += [f"   {'hold ' + k['bench']:<27}{0:>11.1f}{'':>14}{sum(h1) / max(len(h1), 1) * 250:>15.1%}{sum(h2) / max(len(h2), 1) * 250:>15.1%}{_t(h2) if h2 else 0:>11.1f}", ""]
        if best.get(m):
            top = max(best[m])
            L += [f"{m}: the quick trader uses '{top[1]}', the best after costs on 5-minute prices ({top[0] * 250:+.1%} a year). A luck test of 2 or more would be needed to trust it.", ""]
    busy = {**lab_busy(get, L, wait), **lab_fast(get, L, wait)}
    pick.parent.mkdir(parents=True, exist_ok=True)
    pick.write_text(json.dumps({**{m: max(v)[1] for m, v in best.items()}, **busy}))
    out.write_text("\n".join(L) + "\n"); print("\n".join(L))


def lab_fast(get, L, wait):
    """Trading every minute, on the last days of 1-minute prices (the site keeps about a week). Returns {'US fast': rule, ...}."""
    pickd = {}
    for m, k in MARKETS.items():
        days, cost, res = [], round_trip(m), []
        for sh in FAST_SHARES[m]:
            try: days += [x for d, b in to_days(get(sh, "7d", 1), m, 1).items() if len(b) > 200 for x in prepare({d: b}, 1)]
            except Exception as e: L.append(f"{sh}: no 1-minute prices ({type(e).__name__})")
            wait(1.2)
        if not days: continue
        z = k["cash"]
        L += [f"{m}, EVERY MINUTE, 1-minute prices, {len({x['day'] for x in days})} days, one buy and sale costs {cost:.2%}",
              f"   {'rule':<27}{'trades a day':>13}{'a day before costs':>20}{'costs a day':>13}{'a day after costs':>19}   (on {k['cur']}{z:,.0f})"]
        for name, rule in FAST.items():
            r = [day_result(rule, x, 1, k["close"], cost) for x in days]
            g, n = sum(a for a, _ in r) / len(r), sum(b for _, b in r) / len(r)
            res.append((g - n * cost, name))
            L.append(f"   {name:<27}{n:>13.0f}{g * z:>+20,.2f}{n * cost * z:>13,.2f}{(g - n * cost) * z:>+19,.2f}")
        pickd[m + " fast"] = max(res)[1]
        L += [f"{m}: the live test uses '{max(res)[1]}'", ""]
    return pickd


def lab_busy(get, L, wait):
    """The busiest-shares rules on 60 days of 5-minute prices, and holding only at night. Returns {'US busiest': rule, ...}."""
    pickd = {}
    for m, k in MARKETS.items():
        data = {}
        for s in dict.fromkeys(MORE[m] + [k["bench"]]):
            try: data[s] = prepare({d: opening(b, m) for d, b in to_days(get(s, "60d"), m).items()})
            except Exception: pass
            wait(1.2)
        dates = sorted({x["day"] for v in data.values() for x in v})
        if len(dates) < 30 or k["bench"] not in data: L.append(f"{m} busiest shares: too little data"); continue
        at = {s: {x["day"]: i for i, x in enumerate(v)} for s, v in data.items()}
        bench = {x["day"]: x["c"][0] > x["o"][0] for x in data[k["bench"]] if x["c"]}
        dates = dates[11:]; cut = dates[int(len(dates) * 0.6)]
        L += [f"{m}, BUSIEST SHARES of {len(data) - 1}, 5-minute prices: {dates[0]} to {dates[-1]}",
              f"   opening range {5 * OPENING[m]} minutes", f"   {'rule':<31}{'trades':>7}{'won':>6}{'each before':>13}{'cost':>7}{'each after':>12}{'search':>9}{'unseen':>9}{'luck test':>11}   (search/unseen: whole pot, per year, simple)"]
        res = []
        for name, (slots, kind, up) in BUSY.items():
            cost, day_net, each = round_trip(m, slots, SLIP2[m]), {}, []
            for d in dates:
                usual, first = {}, {}
                for s, v in data.items():
                    i = at[s].get(d)
                    if i is None or s == k["bench"] or v[i]["mi"][0] != k["open"]: continue
                    usual[s] = known(v[max(0, i - 16):i]); x = v[i]; first[s] = (x["o"][0], x["h"][0], x["l"][0], x["c"][0], x["v0"])
                r = [(s, busy_trade(data[s][at[s][d]], kind, usual[s][1], k["close"])) for s in busiest(first, usual, slots, up, bench.get(d))]
                r = [g for _, g in r if g is not None]; each += r
                day_net[d] = sum(g - cost for g in r) / slots
            a, b = [v for d, v in day_net.items() if d < cut], [v for d, v in day_net.items() if d >= cut]
            n = max(len(each), 1); res.append((sum(a) / len(a), name))
            L.append(f"   {name:<31}{len(each):>7}{sum(g > cost for g in each) / n:>6.0%}{sum(each) / n:>13.2%}{cost:>7.2%}{sum(each) / n - cost:>12.2%}"
                     f"{sum(a) / len(a) * 250:>9.0%}{sum(b) / len(b) * 250:>9.0%}{_t(b):>11.1f}")
        pickd[m + " busiest"] = max(res)[1]
        L += [f"{m}: the live test uses '{max(res)[1]}', the best in the search days.", ""]
        try:                                                              # only at night: buy at the close, sell at the next open
            h = prepare(to_days(get(k["bench"], "730d", 60), m, 60), 60)
            c = 0.0004 if m == "US" else 15.34 / k["cash"] + 0.0005       # India: selling a fund held overnight costs Rs 15.34 each time
            ng = [x["o"][0] / x["prev"] - 1 for x in h if x["prev"]]; dy = [x["c"][-1] / x["o"][0] - 1 for x in h if x["prev"]]
            L += [f"{m}, {k['bench']} since {h[0]['day']}: only at night {sum(ng) / len(ng) * 250:+.1%} a year before costs, {(sum(ng) / len(ng) - c) * 250:+.1%} after; "
                  f"only by day {sum(dy) / len(dy) * 250:+.1%} before costs", ""]
        except Exception as e: L.append(f"{m} night test: {type(e).__name__}")
    return pickd


# ---------------------------------------------------------------- live, pretend money
class Pot:
    def __init__(s, m, state, name=None):
        s.m, s.k, s.name = m, MARKETS[m], name or m
        s.s = state.setdefault(s.name, dict(cash=s.k["cash"], share=None, qty=0.0, paid=0.0, held=0, bar=None, trades=[], days={}, bench0=None, fees=0.0))
        done = [t for t in s.s["trades"] if t["side"] == "SELL"]
        s.s.setdefault("n", len(done)); s.s.setdefault("won", sum(t["made"] > 0 for t in done))

    def value(s, px): return s.s["cash"] + (s.s["qty"] * px.get(s.s["share"], s.s["paid"]) if s.s["share"] else 0.0)

    def buy(s, share, px, when):
        p = px * (1 + s.k["slip"]); st = s.s
        q = st["cash"] * 0.998 / p; q = math.floor(q) if s.k["whole"] else math.floor(q * 1e6) / 1e6
        if q <= 0: return
        f = fee(s.m, "BUY", q * p); st.update(cash=st["cash"] - q * p - f, share=share, qty=q, paid=p, held=0, fees=st["fees"] + f)
        st["cost"] = q * p + f
        st["trades"].append(dict(t=when, side="BUY", share=share, qty=q, px=p))

    def sell(s, px, when, why):
        p = px * (1 - s.k["slip"]); st = s.s; v = st["qty"] * p; f = fee(s.m, "SELL", v)
        st["trades"].append(dict(t=when, side="SELL", share=st["share"], qty=st["qty"], px=p, made=v - f - st["cost"], why=why))
        st["n"] += 1; st["won"] += v - f > st["cost"]; st["trades"] = st["trades"][-200:]
        st.update(cash=st["cash"] + v - f, share=None, qty=0.0, held=0, fees=st["fees"] + f)


def step(pot, rule, hist, px, now_min, when, bar=5):
    """One look at one market. hist {share: prepared days, the last one is today}, px {share: price now}."""
    k, st = pot.k, pot.s
    if now_min >= k["close"] - 6:
        if st["share"] and st["share"] in px: pot.sell(px[st["share"]], when, "market closing")
        return
    want = {}
    for s, days in hist.items():
        x = days[-1]; i = len(x["c"]) - 1
        if i < 0 or s not in px: continue
        key = f"{x['day']} {x['mi'][i]}"
        mine = st["share"] == s
        if mine and st["bar"] != key: st["held"] += 1; st["bar"] = key
        if rule(x, i, mine, st["held"], bar, k["close"]): want[s] = x["c"][i] / x["o"][0] - 1
        elif mine:
            pot.sell(px[s], when, "signal ended")
            st["skip"] = [s, key]                                            # not back in on the same bar
    if not st["share"] and want and now_min < k["close"] - 12:
        skip = st.get("skip") or [None, None]
        c = {s: v for s, v in want.items() if not (s == skip[0] and f"{hist[s][-1]['day']} {hist[s][-1]['mi'][-1]}" == skip[1])}
        if c:
            s = max(c, key=c.get); pot.buy(s, px[s], when); st["bar"] = f"{hist[s][-1]['day']} {hist[s][-1]['mi'][-1]}"


class BusyPot:
    """Up to three shares at a time, equal parts, chosen after the first 5 minutes."""
    def __init__(s, m, state):
        s.m, s.k = m, MARKETS[m]
        s.s = state.setdefault(m + " busiest", dict(cash=s.k["cash"], hold={}, trades=[], fees=0.0, day=None, watch={}, bench0=None))

    def value(s, px): return s.s["cash"] + sum(h["qty"] * px.get(x, h["paid"]) for x, h in s.s["hold"].items())

    def choose(s, day, first, usual, rule, bench_up):
        slots, kind, up = BUSY[rule]; st = s.s
        st["day"], st["part"] = day, st["cash"] / slots
        st["watch"] = {x: dict(top=first[x][1], low=first[x][2], atr=usual[x][1]) for x in busiest(first, usual, slots, up, bench_up)}

    def step(s, rule, bars, px, now_min, when):
        """bars {share: today's finished bars}, px {share: price now}."""
        st, kind, slip = s.s, BUSY[rule][1], SLIP2[s.m]
        for x, h in list(st["hold"].items()):
            if x not in px: continue
            why = "market closing" if now_min >= s.k["close"] - 6 else "stop" if px[x] <= h["stop"] else None
            if why:
                p = px[x] * (1 - slip); v = h["qty"] * p; f = fee(s.m, "SELL", v); del st["hold"][x]
                st["cash"] += v - f; st["fees"] += f
                st["trades"].append(dict(t=when, side="SELL", share=x, qty=h["qty"], px=p, made=v - f - h["cost"], why=why))
        for x, w in list(st["watch"].items()):
            b = bars.get(x) or []
            over = [i for i in range(1, len(b)) if b[i][4] > w["top"]]
            if not over or x not in px: continue
            del st["watch"][x]                                            # one chance a day
            if over[0] != len(b) - 1 or now_min >= s.k["close"] - 85: continue      # the breakout is old news
            p = px[x] * (1 + slip); q = min(st["part"], st["cash"]) * 0.998 / p; q = math.floor(q) if s.k["whole"] else math.floor(q * 1e6) / 1e6
            stop = stop_price(kind, p, w["low"], w["atr"])
            if q <= 0 or p <= stop: continue
            f = fee(s.m, "BUY", q * p); st["cash"] -= q * p + f; st["fees"] += f
            st["hold"][x] = dict(qty=q, paid=p, cost=q * p + f, stop=stop); st["trades"].append(dict(t=when, side="BUY", share=x, qty=q, px=p))


def report_busy(p, px, rule):
    st, cur, z = p.s, p.k["cur"], p.k["cash"]; v, done = p.value(px), [t for t in p.s["trades"] if t["side"] == "SELL"]
    L = [f"{p.m}, busiest shares: {cur}{v:,.2f} (started {cur}{z:,.2f}, {v - z:+,.2f}); {len(done)} finished trades, {sum(t['made'] > 0 for t in done)} made money, fees {cur}{st['fees']:,.2f}"]
    if st["bench0"] and p.k["bench"] in px: L.append(f"   just holding {p.k['bench']} since the start: {z * (px[p.k['bench']] / st['bench0'] - 1):+,.2f}")
    now = ", ".join(f"{h['qty']:g} {x} bought at {h['paid']:,.2f}, stop {h['stop']:,.2f}" for x, h in st["hold"].items()) or "in cash"
    L.append(f"   rule: {rule}; now: {now}" + (f"; watching {', '.join(st['watch'])}" if st["watch"] else ""))
    return L + [f"   {t['t']}  {t['side']:<4} {t['qty']:g} {t['share']} at {t['px']:,.2f}" + (f"  made {t['made']:+,.2f}  ({t['why']})" if "made" in t else "") for t in st["trades"][-12:]] + [""]


def report(pots, last, rules, out, busy=None):
    L = ["=== quick trader: pretend money, sells everything before the close ===", f"updated {datetime.now(ZoneInfo('Asia/Kolkata')):%d %b %H:%M} IST", ""]
    for m, p in pots.items():
        st, cur, px = p.s, p.k["cur"], last.get(p.m, {})
        v, z = p.value(px), p.k["cash"]
        L.append(f"{m}: {cur}{v:,.2f} (started {cur}{z:,.2f}, {v - z:+,.2f}); {st['n']} finished trades, {st['won']} made money, fees {cur}{st['fees']:,.2f}")
        if st["bench0"] and p.k["bench"] in px: L.append(f"   just holding {p.k['bench']} since the start: {z * (px[p.k['bench']] / st['bench0'] - 1):+,.2f}")
        L.append(f"   rule: {rules.get(m)}; now: " + (f"holds {st['qty']:g} {st['share']} bought at {st['paid']:,.2f}" if st["share"] else "in cash"))
        L += [f"   {t['t']}  {t['side']:<4} {t['qty']:g} {t['share']} at {t['px']:,.2f}" + (f"  made {t['made']:+,.2f}  ({t['why']})" if "made" in t else "") for t in st["trades"][-12:]]
        L.append("")
    for m, p in (busy or {}).items(): L += report_busy(p, last.get(m, {}), rules[m + " busiest"])
    out.write_text("\n".join(L) + "\n")


def busy_look(p, rule, memo, day, mi, last, when):
    """One look for the busiest-shares pot: before the open it learns what is usual, after 5 minutes it chooses, then it trades."""
    m, k = p.m, p.k
    if memo.get("day") != day:
        memo.update(day=day, usual={})
        for s in MORE[m]:
            try: memo["usual"][s] = known(prepare({d: opening(b, m) for d, b in to_days(fetch(s, "1mo"), m).items() if d < day}))
            except urllib.error.HTTPError as e:
                if e.code == 429: raise
            except Exception: pass
            time.sleep(0.5)
        return
    if mi < k["open"] + 5 * OPENING[m] + 1: return
    if p.s["day"] != day:
        first = {}
        for s in MORE[m] + [k["bench"]]:
            try: b = to_days(fetch(s, "1d"), m, upto=time.time()).get(day)
            except urllib.error.HTTPError as e:
                if e.code == 429: raise
                b = None
            except Exception: b = None
            if b and b[0][0] == k["open"] and len(b) >= OPENING[m]: first[s] = opening(b, m)[0][1:]
            time.sleep(0.25)
        if len(first) < len(MORE[m]) // 2: return                           # holiday, or prices not there yet
        bench = first.pop(k["bench"], None)
        p.choose(day, first, memo["usual"], rule, bool(bench and bench[3] > bench[0]))
    bars, px = {}, {}
    for s in set(p.s["watch"]) | set(p.s["hold"]):
        r = fetch(s, "1d")
        if time.time() - r["meta"]["regularMarketTime"] > 300: continue
        px[s] = float(r["meta"]["regularMarketPrice"]); bars[s] = opening(to_days(r, m, upto=time.time()).get(day) or [], m); time.sleep(0.3)
    last[m] = {**last.get(m, {}), **px}
    if not p.s["bench0"] and k["bench"] in last[m]: p.s["bench0"] = last[m][k["bench"]]
    p.step(rule, bars, px, mi, when)


def fast_look(p, rule, day, mi, last, when):
    """One look for the every-minute pot."""
    hist, px, m = {}, {}, p.m
    for s in FAST_SHARES[m]:
        r = fetch(s, "1d", 1); t = to_days(r, m, 1, upto=time.time()).get(day)
        if time.time() - r["meta"]["regularMarketTime"] > 180 or not t: continue
        px[s] = float(r["meta"]["regularMarketPrice"]); hist[s] = prepare({day: t}, 1); time.sleep(0.2)
    if not px: return
    last[m] = {**last.get(m, {}), **px}
    if not p.s["bench0"] and p.k["bench"] in last[m]: p.s["bench0"] = last[m][p.k["bench"]]
    step(p, rule, hist, px, mi, when, 1)


def close_today(m, d):
    """Minute of the day when that market closes on day d. US half days end at 1 pm: 3 July, the day after Thanksgiving, 24 December.
    (No calendar package here: this program runs on plain Python.) India: 15:15 by its own rule."""
    k = MARKETS[m]; full = k.get("full", k["close"])
    half = (d.month, d.day) in ((7, 3), (12, 24)) and d.weekday() < 4 or d.month == 11 and d.weekday() == 4 and 23 <= d.day <= 29
    return min(full, 780) if m == "US" and half else full


def run(home=Path("data"), out=Path("reports/quick.txt")):
    f, pick = home / "quick.json", home / "quick_rule.json"
    while not pick.exists(): time.sleep(20)
    rules = json.loads(pick.read_text()); state = json.loads(f.read_text()) if f.exists() else {}
    pots, old, last = {m: Pot(m, state) for m in MARKETS if m in rules}, {}, {}
    busy, memo = {m: BusyPot(m, state) for m in MARKETS if m + " busiest" in rules}, {m: {} for m in MARKETS}
    fast = {m: Pot(m, state, m + " fast") for m in MARKETS if m + " fast" in rules}
    show = {**pots, **{p.name: p for p in fast.values()}}
    while True:
        start, on = time.time(), False
        for m, p in pots.items():
            k = p.k; now = datetime.now(ZoneInfo(k["tz"])); mi = now.hour * 60 + now.minute; day = f"{now:%F}"
            k.setdefault("full", k["close"]); k["close"] = close_today(m, now.date())
            if now.weekday() > 4 or not k["open"] - 25 <= mi < k["close"]: continue
            on, when = True, f"{datetime.now(ZoneInfo('Asia/Kolkata')):%d %b %H:%M}"
            try:
                if m in busy: busy_look(busy[m], rules[m + " busiest"], memo[m], day, mi, last, when)
                if mi < k["open"] + 5: continue
                if m in fast: fast_look(fast[m], FAST[rules[m + " fast"]], day, mi, last, when)
                if old.get(m, ("",))[0] != day:                              # once a day: the past weeks
                    old[m] = (day, {s: {d: b for d, b in to_days(fetch(s, "1mo"), m).items() if d < day} for s in k["shares"]})
                hist, px = {}, {}
                for s in k["shares"]:
                    r = fetch(s, "1d"); t = to_days(r, m, upto=time.time()).get(day)
                    if time.time() - r["meta"]["regularMarketTime"] > 300 or not t: continue       # holiday, or late prices: no trade on them
                    px[s] = float(r["meta"]["regularMarketPrice"]); hist[s] = prepare({**old[m][1][s], day: t}); time.sleep(0.4)
                if not px: continue
                last[m] = {**last.get(m, {}), **px}
                if not p.s["bench0"] and k["bench"] in px: p.s["bench0"] = px[k["bench"]]
                step(p, RULES[rules[m]], hist, px, mi, when)
                p.s["days"][day] = round(p.value(last[m]), 4)
            except urllib.error.HTTPError as e:
                print(f"{m}: price site said {e.code}", flush=True); time.sleep(900 if e.code == 429 else 60)
            except Exception as e:
                print(f"{m}: {type(e).__name__}: {str(e)[:150]}", flush=True); time.sleep(30)
            f.write_text(json.dumps(state)); report(show, last, rules, out, busy)
        if not out.exists(): report(show, last, rules, out, busy)
        time.sleep(max(5, 60 - (time.time() - start)) if on else 60)


def fastlab(get=fetch, out=Path("reports/quick_fast.txt"), pick=Path("data/quick_rule.json"), wait=time.sleep):
    """Only the every-minute test (seconds, not minutes); adds its rule to the others."""
    L = ["=== fast-lab v1 ===", "What happens to the money when the bot may buy or sell every minute, all day, on real past prices.", ""]
    new = lab_fast(get, L, wait); old = json.loads(pick.read_text()) if pick.exists() else {}
    if new: pick.write_text(json.dumps({**old, **new}))
    out.write_text("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    {"lab": lab, "fastlab": fastlab}.get((sys.argv + [""])[1], run)()
