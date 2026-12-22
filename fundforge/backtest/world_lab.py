"""`world-lab`: hunt for patterns in whole markets instead of single stocks.

Why: a small account pays too much to pick single stocks, and lists of today's stocks flatter every test.
A country's index has neither problem: decades of prices, no "today's winners" list, and one cheap fund to trade.

STAGE 1, the hunt. About 130 rules in 8 families (settings listed in `rules`), on up to 22 countries.
  The search sees prices up to 31 Dec 2012 only. In each family the rule with the best average gain in
  return per unit of risk over all countries is picked. That one rule is then tested ONCE on 2013-today.
  Costs: 0.10% each time the holding changes by 100%. Borrowed money costs US T-bills + 1% a year, idle
  money earns T-bills - 0.25%. Shares pay a flat 2.5% dividend a year while held.
  Passes if, in the unseen years, return per risk beats just holding in at least 2/3 of the countries AND
  the extra return (what just holding more or less of the market cannot explain) has t >= 2.5.

STAGE 2, real funds and the real account. Orders fill at the NEXT morning's opening price (what the bot
  does), with whole units and flat fees in India. US: SPY, SSO (2x fund) and SHY. India: NIFTYBEES or cash.
  Also three published fund-switching rules with their published settings: 9 US sectors, 20 countries and 11
  Indian sectors, each month the 3 best of the last 12 months. These are compared with 500 random
  pickers, both before costs.
  Used instead of the index fund only if, in BOTH halves, it earned more a year AND more per unit of risk,
  its worst fall was at most 5 points deeper, and it passed stage 1 (timing) or beat 95% of the random
  pickers (switching).
All rules above were fixed before the first run.
"""
from __future__ import annotations

import math
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import Config
from ..pipeline import make_provider

VERSION = "world-lab v1"
SPLIT = pd.Timestamp("2013-01-01")
COUNTRY = {"US": "^GSPC", "Japan": "^N225", "Germany": "^GDAXI", "UK": "^FTSE", "France": "^FCHI",
           "Hong Kong": "^HSI", "Canada": "^GSPTSE", "Australia": "^AORD", "Switzerland": "^SSMI",
           "Netherlands": "^AEX", "Spain": "^IBEX", "Austria": "^ATX", "Belgium": "^BFX", "Korea": "^KS11",
           "Taiwan": "^TWII", "India": "^BSESN", "Brazil": "^BVSP", "Mexico": "^MXX", "Singapore": "^STI",
           "Indonesia": "^JKSE", "Malaysia": "^KLSE", "Israel": "^TA125.TA"}
WITH_DIVIDENDS = {"Germany", "Brazil"}          # these two indexes already include dividends
COST = 0.0010
SECTORS_US = ["XLK", "XLF", "XLE", "XLV", "XLI", "XLP", "XLY", "XLU", "XLB"]
ETF_WORLD = ["EWJ", "EWG", "EWU", "EWQ", "EWH", "EWC", "EWA", "EWL", "EWN", "EWP", "EWI", "EWD", "EWS", "EWM",
             "EWW", "EWO", "EWK", "EWZ", "EWY", "EWT"]
SECTORS_IN = ["^NSEBANK", "^CNXIT", "^CNXAUTO", "^CNXFMCG", "^CNXPHARMA", "^CNXMETAL", "^CNXENERGY",
              "^CNXREALTY", "^CNXINFRA", "^CNXMEDIA", "^CNXPSUBANK"]
HK_FUNDS = {"2800.HK": "Hang Seng index", "2833.HK": "Hang Seng index", "3115.HK": "Hang Seng index",
            "3037.HK": "Hang Seng index", "2828.HK": "HK-listed China", "3033.HK": "Hang Seng Tech",
            "3067.HK": "Hang Seng Tech", "3188.HK": "China CSI 300", "2823.HK": "China A50"}


# ------------------------------------------------------------------ the rules: exposure decided at each close
def _hold(enter: pd.Series, leave: pd.Series) -> pd.Series:
    s = pd.Series(np.nan, index=enter.index)
    s[leave.fillna(False)] = 0.0
    s[enter.fillna(False) & ~leave.fillna(False)] = 1.0
    return s.ffill().fillna(0.0)


def dips(d: pd.DataFrame) -> dict[str, pd.Series]:
    """1 while a 'dip' trade is open, else 0."""
    c, r = d["close"], d["close"].pct_change()
    up, dn = r.clip(lower=0), (-r).clip(lower=0)
    rsi = 100 * up.ewm(alpha=0.5, adjust=False).mean() / (up + dn).ewm(alpha=0.5, adjust=False).mean().replace(0, np.nan)
    ibs = (c - d["low"]) / (d["high"] - d["low"]).where(lambda x: x > 0)
    ma5 = c.rolling(5).mean()
    out = {f"RSI2<{k}": _hold(rsi < k, c > ma5) for k in (5, 10, 20)}
    out |= {f"close near day's low<{k}": _hold(ibs < k, ibs > 0.8) for k in (0.1, 0.2, 0.3)}
    out |= {f"{k} down days": _hold((r < 0).rolling(k).sum() == k, r > 0) for k in (2, 3, 4)}
    out |= {f"fall {k}% hold {n}d": (r < -k / 100).astype(float).rolling(n, min_periods=1).max()
            for k in (1.5, 2, 3) for n in (1, 3, 5)}
    out["7-day low"] = _hold(c <= c.rolling(7).min(), c >= c.rolling(7).max())
    return out


def rules(d: pd.DataFrame) -> dict[str, dict[str, pd.Series]]:
    """family -> rule name -> exposure (0 = out, 1 = in, 2 = in with a 2x fund)."""
    c, r = d["close"], d["close"].pct_change()
    ma = {n: c.rolling(n).mean() for n in (50, 100, 150, 200, 250)}
    above = {n: (c > m).astype(float).where(m.notna(), 0.0) for n, m in ma.items()}
    f: dict[str, dict[str, pd.Series]] = {k: {} for k in (
        "dips only", "in, double on dips", "trend", "double in trend", "steady risk", "winter only",
        "month turn", "trend + dips")}
    for name, s in dips(d).items():
        for flt, w in (("", 1.0), (" in uptrend", above[200])):
            f["dips only"][name + flt] = s * w
            f["in, double on dips"][name + flt] = 1 + s * w
    for n, m in ma.items():
        for band in (0, 0.02):
            s = _hold(c > m * (1 + band), c < m * (1 - band))
            f["trend"][f"above {n}-day average, band {band:.0%}"] = s
            f["double in trend"][f"above {n}-day average, band {band:.0%}"] = 2 * s
    for n in (126, 252):
        s = (c > c.shift(n)).astype(float)
        f["trend"][f"up over {n} days"] = s
        f["double in trend"][f"up over {n} days"] = 2 * s
    vol = r.rolling(20).std() * math.sqrt(252)
    for tgt in (0.10, 0.15, 0.20):
        for cap in (1, 2):
            e = (tgt / vol).clip(upper=cap).fillna(0)
            f["steady risk"][f"aim {tgt:.0%} swings, max {cap}x"] = (e * 5).round() / 5
    mth = pd.Series(c.index.month, index=c.index)
    f["winter only"]["November to April"] = mth.shift(-1).fillna(mth).isin([11, 12, 1, 2, 3, 4]).astype(float)
    # trading day of the month, and days left (known in advance from the exchange calendar)
    per = c.index.to_period("M")
    nth = pd.Series(c.groupby(per).cumcount().to_numpy() + 1, index=c.index)
    left = pd.Series(c.groupby(per).cumcount(ascending=False).to_numpy(), index=c.index)
    left[per == per[-1]] = 99                                  # the current month is not finished
    for a in (1, 3):
        for b in (3, 5):
            f["month turn"][f"last {a} and first {b} days"] = ((left <= a) & (left > 0) | (left == 0) | (nth < b)).astype(float)
    dd = dips(d)
    for n in (150, 200, 250):
        for k in ("RSI2<10", "close near day's low<0.2"):
            f["trend + dips"][f"above {n}-day average, double on {k}; below it only on {k}"] = above[n] + dd[k]
    return f


# ------------------------------------------------------------------ scoring
def net(exp: pd.Series, r: pd.Series, rf: pd.Series, lag: int = 1) -> pd.Series:
    """Daily return above T-bills. lag 1 = traded at the close that gave the signal, 2 = a full day later."""
    e = exp.shift(lag).fillna(0.0)
    bor, idle = (e - 1).clip(lower=0), (1 - e).clip(lower=0)
    return e * r - bor * (rf + 0.01 / 252) + idle * (rf - 0.0025 / 252).clip(lower=0) \
        - e.diff().abs().fillna(0) * COST - rf


def sharpe(x: pd.Series) -> float:
    return float(x.mean() / x.std() * math.sqrt(252)) if len(x) > 100 and x.std() > 0 else 0.0


def alpha_t(s: pd.Series, h: pd.Series, lags: int = 5) -> tuple[float, float]:
    """Yearly return not explained by holding the market, and its t value (Newey-West)."""
    df = pd.concat([s, h], axis=1).dropna().to_numpy()
    X = np.column_stack([np.ones(len(df)), df[:, 1]])
    inv = np.linalg.inv(X.T @ X)
    b = inv @ X.T @ df[:, 0]
    u = X * (df[:, 0] - X @ b)[:, None]
    S = u.T @ u
    for k in range(1, lags + 1):
        g = u[k:].T @ u[:-k]
        S += (1 - k / (lags + 1)) * (g + g.T)
    return float(b[0] * 252), float(b[0] / math.sqrt((inv @ S @ inv)[0, 0]))


def yearly(r: pd.Series) -> float:
    return float((1 + r).prod() ** (252 / max(len(r), 1)) - 1)


# ------------------------------------------------------------------ stage 2: a real account
def account(px: pd.DataFrame, op: pd.DataFrame, want: dict[int, dict[str, float]], start: int, capital: float,
            cost: float, fee: float, whole: bool) -> tuple[pd.Series, int]:
    """want[i] = target weights decided at close i, filled at the open of day i+1."""
    names, col = list(px.columns), {t: k for k, t in enumerate(px.columns)}
    P, O = px.to_numpy(), op.to_numpy()
    q, cash, eq, n = np.zeros(len(names)), capital, np.empty(len(px) - start), 0
    todo = None
    for i in range(start, len(px)):
        if todo is not None:
            o = np.where(np.isfinite(O[i]) & (O[i] > 0), O[i], P[i])
            total = cash + float(np.nansum(q * o))
            tgt = np.zeros(len(names))
            for t, w in todo.items():
                if np.isfinite(o[col[t]]):
                    tgt[col[t]] = w * total * 0.995 / o[col[t]]
            if whole:
                tgt = np.floor(tgt)
            for k in np.flatnonzero(tgt < q):
                if tgt[k] == 0 or (q[k] - tgt[k]) * o[k] > 0.05 * total:
                    cash += (q[k] - tgt[k]) * o[k] * (1 - cost) - fee
                    q[k], n = tgt[k], n + 1
            for k in np.flatnonzero(tgt > q):
                b = min(tgt[k] - q[k], cash / (o[k] * (1 + cost)))
                b = math.floor(b) if whole else b
                if b > 0 and (q[k] == 0 or b * o[k] > 0.05 * total):
                    cash -= b * o[k] * (1 + cost)
                    q[k], n = q[k] + b, n + 1
        eq[i - start] = cash + float(np.nansum(q * P[i]))
        todo = want.get(i)
    return pd.Series(eq, index=px.index[start:]), n


def fund_weights(e: float, one: str, two: str | None, idle: str | None) -> dict[str, float]:
    e = min(e, 2.0 if two else 1.0)
    w = {one: e} if e <= 1 else {one: 2 - e, two: e - 1}
    if idle and e < 1:
        w[idle] = 1 - e
    return {k: v for k, v in w.items() if v > 0.01}


def orders(exp: pd.Series, one, two, idle) -> dict[int, dict[str, float]]:
    out, last = {}, None
    for i, e in enumerate(exp.to_numpy()):
        e = min(e, 2.0 if two else 1.0)
        if last is None or abs(e - last) > 0.15:
            out[i], last = fund_weights(e, one, two, idle), e
    return out


def top3(px: pd.DataFrame, start: int, offset: int, rng: np.random.Generator | None = None,
         park: str | None = None) -> dict[int, dict[str, float]]:
    """Each month (21 trading days) the 3 with the best last-12-months return; rng = random 3 instead."""
    out, P = {}, px.to_numpy()
    for i in range(start + offset, len(px), 21):
        ok = np.flatnonzero(np.isfinite(P[i]) & np.isfinite(P[i - 252]))
        if len(ok) < 5:
            continue
        best = rng.choice(ok, 3, replace=False) if rng is not None else ok[np.argsort(P[i, ok] / P[i - 252, ok] - 1)[-3:]]
        out[i] = {px.columns[k]: 1 / 3 for k in best}
    if start not in out and out:
        out[start] = out[min(out)] if offset == 0 else {}
    return out


def line(name: str, eq: pd.Series, n: int, ref: pd.Series | None, rf: pd.Series) -> tuple[str, dict]:
    r = eq.pct_change().dropna()
    x = r - rf.reindex(r.index).fillna(0)
    k = len(r) // 2
    s = {"y": yearly(r), "y1": yearly(r[:k]), "y2": yearly(r[k:]), "s1": sharpe(x[:k]), "s2": sharpe(x[k:]),
         "dd": float((eq / eq.cummax() - 1).min()), "n": n / (len(r) / 252)}
    return (f"  {name:<44} {s['y'] * 100:>6.1f}% {s['y1'] * 100:>6.1f}% {s['y2'] * 100:>6.1f}% {s['s1']:>6.2f} {s['s2']:>6.2f} "
            f"{s['dd'] * 100:>7.1f}% {s['n']:>7.1f}"), s


def better(s: dict, i: dict) -> bool:
    return s["y1"] > i["y1"] and s["y2"] > i["y2"] and s["s1"] > i["s1"] and s["s2"] > i["s2"] and s["dd"] >= i["dd"] - 0.05


HEAD = f"  {'':<44} {'yearly':>7} {'half 1':>7} {'half 2':>7} {'risk1':>6} {'risk2':>6} {'worst':>8} {'trades':>7} {'at close':>9}"


# ------------------------------------------------------------------ main
def cmd_world_lab(cfg: Config, args) -> None:
    prov, today = make_provider(cfg), pd.Timestamp(date.today())
    L = [f"=== {VERSION} ===", __doc__.strip(), ""]

    def get(names, start):
        out = {}
        for t in names:                                         # one at a time: different calendars and lengths
            h = prov.history([t], start, date.today()).get(t)
            if h is not None and len(h) > 700:
                out[t] = h[h.index < today]
        return out

    bill = get(["^IRX"], date(1960, 1, 1))["^IRX"]["close"] / 100 / 252

    # ---- stage 1
    raw = get(COUNTRY.values(), date(1950, 1, 1))
    data = {}
    for k, t in COUNTRY.items():
        if t in raw:
            d = raw[t]
            d = d[d.index >= "1995-01-01"] if k == "Brazil" else d
            r = d["close"].pct_change()
            if (d.index < SPLIT).sum() > 1000:
                data[k] = (d, r.where(r.abs() < 0.35, 0.0).fillna(0) + (0 if k in WITH_DIVIDENDS else 0.025 / 252),
                           bill.reindex(d.index, method="ffill").fillna(0.0))
    L.append(f"STAGE 1: {len(data)} countries: " + ", ".join(f"{k} from {d.index[0].year}" for k, (d, _, _) in data.items()))
    H = {k: net(pd.Series(1.0, d.index), r, rf) for k, (d, r, rf) in data.items()}
    score: dict[tuple, dict] = {}
    for k, (d, r, rf) in data.items():                          # pass 1: nothing after 2012 is even calculated
        a = d.index < SPLIT
        for fam, vs in rules(d[a]).items():
            for name, e in vs.items():
                s = net(e, r[a], rf[a]).iloc[260:]
                score.setdefault((fam, name), {})[k] = sharpe(s) - sharpe(H[k][a].iloc[260:])
    L.append(f"  {len(score)} rules searched on years up to 2012.")
    hold_all = pd.DataFrame({k: h[h.index >= SPLIT] for k, h in H.items()}).mean(axis=1)
    picks, passed = {}, {}
    fams = list(dict.fromkeys(f for f, _ in score))
    L += ["", "  Best rule of each family by the search years, then its ONE test on 2013-today:",
          "  (gain = extra return per unit of risk against holding; 'extra' = yearly return the market can't explain)"]
    best_of = {}
    for fam in fams:
        cand = {n: float(np.mean(list(v.values()))) for (f, n), v in score.items() if f == fam}
        best_of[fam] = (max(cand, key=cand.get), max(cand.values()), len(cand))
    unseen: dict[str, dict] = {f: {"close": {}, "late": {}} for f in fams}
    for k, (d, r, rf) in data.items():                          # pass 2: only the 8 chosen rules
        rl = rules(d)
        for fam in fams:
            e = rl[fam][best_of[fam][0]]
            for lag, w in ((1, "close"), (2, "late")):
                x = net(e, r, rf, lag)
                unseen[fam][w][k] = x[x.index >= SPLIT]
    for fam in fams:
        best, top, n_c = best_of[fam]
        v = unseen[fam]
        gains = {k: sharpe(v["close"][k]) - sharpe(H[k][H[k].index >= SPLIT]) for k in data}
        avg = pd.DataFrame(v["close"]).mean(axis=1)
        a, t = alpha_t(avg, hold_all)
        al, tl = alpha_t(pd.DataFrame(v["late"]).mean(axis=1), hold_all)
        win = float(np.mean([g > 0 for g in gains.values()]))
        won_search = float(np.mean([g > 0 for g in score[(fam, best)].values()]))
        picks[fam], passed[fam] = best, win >= 2 / 3 and t >= 2.5
        L += [f"  {fam.upper()}: {best}  (best of {n_c})",
              f"     search years: gain {top:+.2f}, better in {won_search * 100:.0f}% of countries",
              f"     UNSEEN years: gain {np.mean(list(gains.values())):+.2f}, better in {win * 100:.0f}% of countries, extra {a * 100:+.1f}% "
              f"a year (t {t:.1f}); a day late: {al * 100:+.1f}% (t {tl:.1f})   => {'PASS' if passed[fam] else 'fail'}",
              f"     US {gains.get('US', 0):+.2f}, India {gains.get('India', 0):+.2f}, Hong Kong {gains.get('Hong Kong', 0):+.2f}"]
    L.append("")
    Path(args.out).write_text("\n".join(L) + "\n(stage 2 running)\n")

    # ---- stage 2: timing with real funds
    decide: dict[str, list] = {"US": [], "NSE": []}
    us = get(["SPY", "SSO", "SHY"], date(1993, 1, 1))
    nse = get(["NIFTYBEES.NS"], date(2002, 1, 1))
    for m, funds, one, two, idle in (("US", us, "SPY", "SSO", "SHY"), ("NSE", nse, "NIFTYBEES.NS", None, None)):
        if one not in funds:
            L.append(f"{m}: fund prices missing")
            continue
        base = funds[one]
        px = pd.DataFrame({t: h["close"] for t, h in funds.items()}).reindex(base.index)
        op = pd.DataFrame({t: h["open"] for t, h in funds.items()}).reindex(base.index)
        first = max(h.index[0] for h in funds.values())
        start = max(260, int(base.index.searchsorted(first)))
        cap, cost, fee = float(cfg.get(f"markets.{m}.starting_capital")), (0.0010 if m == "US" else 0.0017), (0.0 if m == "US" else 16.0)
        rf = bill.reindex(base.index, method="ffill").fillna(0.0)
        L += [f"STAGE 2, {m} TIMING: {', '.join(funds)}, account {cap:,.0f}, from {base.index[start].date()}, filled next morning", HEAD]
        eq, n = account(px, op, {start: {one: 1.0}}, start, cap, cost, fee, m != "US")
        txt, i = line("index fund, just hold", eq, n, None, rf)
        L.append(txt)
        if two:
            eq, n = account(px, op, {start: {two: 1.0}}, start, cap, cost, fee, False)
            L.append(line("2x fund, just hold", eq, n, None, rf)[0])
        rl = rules(base)
        for fam, name in picks.items():
            if not two and ("double" in fam):
                continue
            e = rl[fam][name]
            od = {k: v for k, v in orders(e.iloc[start:], one, two, idle).items()}
            eq, n = account(px, op, {k + start: v for k, v in od.items()}, start, cap, cost, fee, m != "US")
            txt, s = line(f"{fam}: {name}"[:44], eq, n, None, rf)
            ok = better(s, i) and passed[fam]
            # for information: the same orders filled at the close that gave the signal (needs a bot that trades at 3:25 pm)
            near, _ = account(px, px.shift(1), {k + start: v for k, v in od.items()}, start, cap, cost, fee, m != "US")
            L.append(f"{txt} {yearly(near.pct_change().dropna()) * 100:>8.1f}%" + ("  QUALIFIES" if ok else ""))
            if ok:
                decide[m].append((s["y"], f"{fam}: {name}"))
        L.append("")

    # ---- stage 2: switching between funds
    for m, title, names, ref, cost, fee, extra in (
            ("US", "9 US SECTORS", SECTORS_US, "SPY", 0.0010, 0.0, 0.0),
            ("US", "20 COUNTRIES", ETF_WORLD, "SPY", 0.0010, 0.0, 0.0),
            ("NSE", "11 INDIAN SECTORS (indexes + 1.0% a year dividends less fund fees)", SECTORS_IN, "NIFTYBEES.NS", 0.0017, 16.0, 0.010)):
        got = get(names, date(1996, 1, 1))
        refh = (us if m == "US" else nse).get(ref)
        if len(got) < 6 or refh is None:
            L.append(f"STAGE 2, {title}: only {len(got)} price histories, skipped")
            continue
        idx = refh.index
        px = pd.DataFrame({t: h["close"] for t, h in got.items()}).reindex(idx).ffill(limit=5)
        op = pd.DataFrame({t: h["open"] for t, h in got.items()}).reindex(idx)
        if extra:
            grow = np.exp(np.arange(len(idx)) * extra / 252)
            px, op = px.mul(grow, axis=0), op.mul(grow, axis=0)
        n_ok = px.notna().sum(axis=1)
        start = max(260, int(np.argmax((n_ok >= min(9, len(got))).to_numpy())) + 253)
        cap = float(cfg.get(f"markets.{m}.starting_capital"))
        rf = bill.reindex(idx, method="ffill").fillna(0.0)
        L += [f"STAGE 2, {title}: {len(got)} funds, account {cap:,.0f}, from {idx[start].date()}", HEAD]
        rp = pd.DataFrame({ref: refh["close"]})
        ro = pd.DataFrame({ref: refh["open"]})
        eq, n = account(rp, ro, {start: {ref: 1.0}}, start, cap, cost, fee, False)
        txt, i = line(f"index fund ({ref})", eq, n, None, rf)
        L.append(txt)
        runs = []
        for off in (0, 5, 10, 15):
            eq, n = account(px, op, top3(px, start, off), start, cap, cost, fee, False)
            runs.append(line("", eq.iloc[off + 1:], n, None, rf)[1])
        s = {k: float(np.mean([x[k] for x in runs])) for k in runs[0]}
        # skill check before any costs (random pickers trade more, so fees alone would make them look bad)
        gross = float(np.mean([yearly(account(px, op, top3(px, start, off), start, cap, 0, 0, False)[0].iloc[off + 1:]
                                      .pct_change().dropna()) for off in (0, 5, 10, 15)]))
        rng = np.random.default_rng(7)
        rnd = []
        for _ in range(500):
            eq, n = account(px, op, top3(px, start, 0, rng), start, cap, 0, 0, False)
            rnd.append(yearly(eq.pct_change().dropna()))
        beat = float(np.mean(np.array(rnd) < gross))
        ok = better(s, i) and beat >= 0.95
        L += [f"  {'3 strongest of last 12 months (4 start days)':<44} {s['y'] * 100:>6.1f}% {s['y1'] * 100:>6.1f}% {s['y2'] * 100:>6.1f}% "
              f"{s['s1']:>6.2f} {s['s2']:>6.2f} {s['dd'] * 100:>7.1f}% {s['n']:>7.1f}{'  QUALIFIES' if ok else ''}",
              f"  before costs: the rule {gross * 100:.1f}% a year, random 3 average {np.mean(rnd) * 100:.1f}%; it beats {beat * 100:.0f}% of 500 random pickers", ""]
        if ok:
            decide[m].append((s["y"], f"3 strongest of {title}"))

    # ---- which Hong Kong index funds can the account afford?
    from ..data.lots import lots_for
    hk = get(HK_FUNDS, date(2010, 1, 1))
    lots = lots_for(cfg, "HK")
    cap = float(cfg.get("markets.HK.starting_capital"))
    L.append(f"HONG KONG FUNDS: smallest order against an account of HK${cap:,.0f}")
    for t, h in hk.items():
        lot = lots.table.get(t)
        p = float(h["close"].iloc[-1])
        L.append(f"  {t} {HK_FUNDS[t]:<18} price {p:>7.2f} x lot {lot} = HK${p * (lot or 0):>8,.0f}   prices since {h.index[0].date()}")
    L.append("")
    for m, d in decide.items():
        L.append(f"DECISION {m}: " + (max(d)[1] if d else "nothing beat the index fund under the rule"))
    txt = "\n".join(L) + "\n"
    Path(args.out).write_text(txt)
    print(txt)
