#!/usr/bin/env python3
"""The quick trader: looks at live prices every minute, buys and sells the same day, never holds overnight. PRETEND MONEY ONLY.

    python3 quick.py lab     test every quick rule on past prices, after costs (reports/quick_lab.txt)
    python3 quick.py run     trade the best one live with pretend money (reports/quick.txt); runs as a service

The test and the live trader use the same code: a rule sees the 5-minute bars that are finished, nothing later, and trades at
the next price. Only what comes with Python is used, so it stays small on the 1 GB server. There is no broker in this file.
"""
import json
import math
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

MARKETS = {
    "US": dict(tz="America/New_York", open=570, close=960, cur="$", cash=100.0, whole=False, bench="SPY", slip=0.0001,
               shares=["SPY", "QQQ", "NVDA", "TSLA", "AAPL", "AMZN"]),
    "INDIA": dict(tz="Asia/Kolkata", open=555, close=930, cur="Rs ", cash=10_000.0, whole=True, bench="NIFTYBEES.NS", slip=0.0002,
                  shares=["NIFTYBEES.NS", "RELIANCE.NS", "HDFCBANK.NS", "ICICIBANK.NS", "SBIN.NS", "INFY.NS"]),
}


def fee(m, side, value):
    """US at Alpaca: no commission, about 2 cents of official fees a sale. India same-day: 0.03% (at most Rs 20) + exchange + GST, tax."""
    if m == "US":
        return 0.02 if side == "SELL" else 0.0
    b = min(20.0, 0.0003 * value) + 0.0000307 * value
    return b * 1.18 + (0.00025 if side == "SELL" else 0.00003) * value


# ---------------------------------------------------------------- prices
def fetch(sym, rng, bar=5):
    u = f"https://query1.finance.yahoo.com/v8/finance/chart/{sym}?range={rng}&interval={bar}m&includePrePost=false"
    with urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"}), timeout=30) as r:
        return json.load(r)["chart"]["result"][0]


def to_days(res, m, bar=5, upto=None):
    """{date: [(minute of day, o, h, l, c, v), ...]}, finished regular-session bars only."""
    tz, days, q = ZoneInfo(MARKETS[m]["tz"]), {}, res["indicators"]["quote"][0]
    for i, ts in enumerate(res.get("timestamp") or []):
        o, h, lo, c, v = (q[k][i] for k in ("open", "high", "low", "close", "volume"))
        t = datetime.fromtimestamp(ts, tz); mi = t.hour * 60 + t.minute
        if None in (o, h, lo, c) or ts % 60 or (mi - MARKETS[m]["open"]) % bar or not MARKETS[m]["open"] <= mi < MARKETS[m]["close"]:
            continue
        if upto and ts + bar * 60 > upto:
            continue
        days.setdefault(f"{t:%F}", []).append((mi, o, h, lo, c, v or 0))
    return days


def prepare(days, bar=5):
    """Adds what the rules look at. Every value at bar i uses bars up to i only."""
    out, prev, past, ef, es, el, gains = [], None, [], None, None, None, []
    for d in sorted(days):
        b = days[d]
        x = dict(day=d, mi=[r[0] for r in b], o=[r[1] for r in b], h=[r[2] for r in b], l=[r[3] for r in b], c=[r[4] for r in b],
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


def round_trip(m):
    v = MARKETS[m]["cash"]
    return (fee(m, "BUY", v) + fee(m, "SELL", v)) / v + 2 * MARKETS[m]["slip"]


# ---------------------------------------------------------------- the test
def _t(xs):
    n = len(xs); a = sum(xs) / n; s = math.sqrt(sum((x - a) ** 2 for x in xs) / max(n - 1, 1))
    return a / s * math.sqrt(n) if s else 0.0


def lab(get=fetch, out=Path("reports/quick_lab.txt"), pick=Path("data/quick_rule.json"), wait=time.sleep):
    L = ["=== quick-lab v1 ===", "Buying and selling within one day, on past prices, after costs. Six shares a market, equal money, no overnight holding.",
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
    pick.parent.mkdir(parents=True, exist_ok=True)
    pick.write_text(json.dumps({m: max(v)[1] for m, v in best.items()}))
    out.write_text("\n".join(L) + "\n"); print("\n".join(L))


# ---------------------------------------------------------------- live, pretend money
class Pot:
    def __init__(s, m, state):
        s.m, s.k = m, MARKETS[m]
        s.s = state.setdefault(m, dict(cash=s.k["cash"], share=None, qty=0.0, paid=0.0, held=0, bar=None, trades=[], days={}, bench0=None, fees=0.0))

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
        st.update(cash=st["cash"] + v - f, share=None, qty=0.0, held=0, fees=st["fees"] + f)


def step(pot, rule, hist, px, now_min, when):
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
        if rule(x, i, mine, st["held"], 5, k["close"]): want[s] = x["c"][i] / x["o"][0] - 1
        elif mine:
            pot.sell(px[s], when, "signal ended")
            st["skip"] = [s, key]                                            # not back in on the same bar
    if not st["share"] and want and now_min < k["close"] - 12:
        skip = st.get("skip") or [None, None]
        c = {s: v for s, v in want.items() if not (s == skip[0] and f"{hist[s][-1]['day']} {hist[s][-1]['mi'][-1]}" == skip[1])}
        if c:
            s = max(c, key=c.get); pot.buy(s, px[s], when); st["bar"] = f"{hist[s][-1]['day']} {hist[s][-1]['mi'][-1]}"


def report(pots, last, rules, out):
    L = ["=== quick trader: pretend money, sells everything before the close ===", f"updated {datetime.now(ZoneInfo('Asia/Kolkata')):%d %b %H:%M} IST", ""]
    for m, p in pots.items():
        st, cur, px = p.s, p.k["cur"], last.get(m, {})
        v, z = p.value(px), p.k["cash"]; done = [t for t in st["trades"] if t["side"] == "SELL"]
        L.append(f"{m}: {cur}{v:,.2f} (started {cur}{z:,.2f}, {v - z:+,.2f}); {len(done)} finished trades, {sum(t['made'] > 0 for t in done)} made money, fees {cur}{st['fees']:,.2f}")
        if st["bench0"] and p.k["bench"] in px: L.append(f"   just holding {p.k['bench']} since the start: {z * (px[p.k['bench']] / st['bench0'] - 1):+,.2f}")
        L.append(f"   rule: {rules.get(m)}; now: " + (f"holds {st['qty']:g} {st['share']} bought at {st['paid']:,.2f}" if st["share"] else "in cash"))
        L += [f"   {t['t']}  {t['side']:<4} {t['qty']:g} {t['share']} at {t['px']:,.2f}" + (f"  made {t['made']:+,.2f}  ({t['why']})" if "made" in t else "") for t in st["trades"][-12:]]
        L.append("")
    out.write_text("\n".join(L) + "\n")


def run(home=Path("data"), out=Path("reports/quick.txt")):
    f, pick = home / "quick.json", home / "quick_rule.json"
    while not pick.exists(): time.sleep(20)
    rules = json.loads(pick.read_text()); state = json.loads(f.read_text()) if f.exists() else {}
    pots, old, last = {m: Pot(m, state) for m in MARKETS if m in rules}, {}, {}
    while True:
        start, busy = time.time(), False
        for m, p in pots.items():
            k = p.k; now = datetime.now(ZoneInfo(k["tz"])); mi = now.hour * 60 + now.minute; day = f"{now:%F}"
            if now.weekday() > 4 or not k["open"] + 5 <= mi < k["close"]: continue
            busy = True
            try:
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
                step(p, RULES[rules[m]], hist, px, mi, f"{datetime.now(ZoneInfo('Asia/Kolkata')):%d %b %H:%M}")
                p.s["days"][day] = round(p.value(last[m]), 4)
            except urllib.error.HTTPError as e:
                print(f"{m}: price site said {e.code}", flush=True); time.sleep(900 if e.code == 429 else 60)
            except Exception as e:
                print(f"{m}: {type(e).__name__}: {str(e)[:150]}", flush=True); time.sleep(30)
            f.write_text(json.dumps(state)); report(pots, last, rules, out)
        if not out.exists(): report(pots, last, rules, out)
        time.sleep(max(5, 60 - (time.time() - start)) if busy else 60)


if __name__ == "__main__":
    lab() if sys.argv[1:] == ["lab"] else run()
