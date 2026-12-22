"""`fund-lab`: a small account can't buy ten good stocks, but it can buy funds. Does moving between a
few broad funds beat just holding the index fund?

Funds were chosen for breadth before looking at any result:
  US account:    SPY (US shares), EFA (other rich countries), EEM (emerging: China, India...), GLD (gold),
                 IEF (US government bonds)
  India account: NIFTYBEES (NIFTY 50), JUNIORBEES (next 50), GOLDBEES (gold), MON100 (Nasdaq 100 in rupees)
Rules come from published work with their published settings (nothing is tuned here):
  mix      equal money in all funds, put back to equal once a year (plain diversification)
  best2    each month hold the 2 funds with the best last-12-months return, each only if that return is
           positive, else cash (dual momentum, Antonacci)
  trend    equal money in all funds, but each only while above its own 10-month average (Faber)
Whole units, the flat fee per sale and slippage are paid. Four different starting days are averaged.

Rule fixed BEFORE the results: use a method instead of the index fund only if, after costs, its return
per unit of risk was better in BOTH halves, its worst fall was smaller, and it earned at least as much a
year as the index fund minus 1 point. If two qualify, the one with the higher yearly return.
v2 adds a check on the winner: take each fund out in turn. If the method stops qualifying without one
particular fund, the result rested on that fund's lucky run.
"""
from __future__ import annotations

import math
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import Config
from ..pipeline import make_provider

VERSION = "fund-lab v2"
SETS = {"US": ["SPY", "EFA", "EEM", "GLD", "IEF"],
        "NSE": ["NIFTYBEES.NS", "JUNIORBEES.NS", "GOLDBEES.NS", "MON100.NS"]}
COST = {"US": 0.0010, "NSE": 0.0017}
FEE = {"US": 0.0, "NSE": 16.0}
METHODS = ("index", "mix", "best2", "trend")


def weights(method: str, hist: pd.DataFrame, month_i: int, old: dict | None) -> dict | None:
    """Target weights from prices up to today only. None = leave everything as it is."""
    names = list(hist.columns)
    if method == "index":
        return {names[0]: 0.98} if old is None else None
    if method == "mix":
        return {t: 0.98 / len(names) for t in names} if old is None or month_i % 12 == 0 else None
    if method == "best2":
        r = hist.iloc[-1] / hist.iloc[-253] - 1
        return {t: 0.49 for t in r.nlargest(2).index if r[t] > 0}
    if method == "trend":
        ma = hist.iloc[-210:].mean()
        return {t: 0.98 / len(names) for t in names if hist[t].iloc[-1] > ma[t]}
    raise KeyError(method)


def simulate(px: pd.DataFrame, method: str, capital: float, cost: float, fee: float, whole: bool,
             offset: int = 0) -> tuple[pd.Series, int, float]:
    cash, q, eq, trades, fees, pending = capital, {t: 0.0 for t in px.columns}, {}, 0, 0.0, None
    start, m_i, last = 260 + offset, -1, None
    P = px.to_numpy()
    col = {t: i for i, t in enumerate(px.columns)}
    for i in range(start, len(px)):
        p = P[i]
        if pending is not None:                              # decided yesterday, traded at today's close
            total = cash + sum(q[t] * p[col[t]] for t in q)
            want = {t: pending.get(t, 0.0) * total / p[col[t]] for t in q}
            if whole:
                want = {t: math.floor(v) for t, v in want.items()}
            for t in q:                                      # sells first; skip changes under 3% of the account
                d = want[t] - q[t]
                if d < 0 and (want[t] == 0 or -d * p[col[t]] > 0.03 * total):
                    cash += -d * p[col[t]] * (1 - cost) - fee
                    q[t], trades, fees = want[t], trades + 1, fees + fee
            for t in q:
                d = want[t] - q[t]
                if d > 0 and (q[t] == 0 or d * p[col[t]] > 0.03 * total):
                    d = min(d, cash / (p[col[t]] * (1 + cost)))
                    d = math.floor(d) if whole else d
                    if d > 0:
                        cash -= d * p[col[t]] * (1 + cost)
                        q[t], trades = q[t] + d, trades + 1
            pending = None
        eq[px.index[i]] = cash + sum(q[t] * p[col[t]] for t in q)
        if last is None or (i - start) % 21 == 0:
            m_i += 1
            w = weights(method, px.iloc[:i + 1], m_i, last)
            if w is not None:
                pending, last = w, w
    return pd.Series(eq), trades, fees


def stat(eq: pd.Series) -> dict:
    r = eq.pct_change().dropna()
    return {"yearly": (eq.iloc[-1] / eq.iloc[0]) ** (252 / len(r)) - 1,
            "sharpe": r.mean() / r.std() * math.sqrt(252) if r.std() > 0 else 0.0,
            "worst": float((eq / eq.cummax() - 1).min())}


def cmd_fund_lab(cfg: Config, args) -> None:
    prov, end = make_provider(cfg), date.today()
    L = [f"=== {VERSION} ===", __doc__.strip(), ""]
    decide = {}
    for m, names in SETS.items():
        h = prov.history(names, date(2004, 1, 1), end)
        have = [t for t in names if t in h and len(h[t]) > 1500]
        px = pd.DataFrame({t: h[t]["close"] for t in have}).sort_index().ffill(limit=5).dropna()
        if names[0] not in px or len(px) < 1500:
            L.append(f"{m}: not enough fund history ({', '.join(have)})")
            continue
        cap = float(cfg.get(f"markets.{m}.starting_capital"))
        L += [f"{m}: {', '.join(have)} from {px.index[0].date()} to {px.index[-1].date()} "
              f"(first year only used to look back), account {cap:,.0f}",
              f"  {'method':<8} {'yearly':>7} {'half 1':>7} {'half 2':>7} {'risk1':>6} {'risk2':>6} {'worst fall':>10} "
              f"{'trades/yr':>9} {'range by start':>15}"]
        res = {}
        for meth in METHODS:
            runs = []
            for off in (0, 5, 10, 15):
                eq, tr, _ = simulate(px, meth, cap, COST[m], FEE[m], m != "US", off)
                a, k = stat(eq), len(eq) // 2
                b, c = stat(eq.iloc[:k]), stat(eq.iloc[k:])
                runs.append({**a, "y1": b["yearly"], "y2": c["yearly"], "s1": b["sharpe"], "s2": c["sharpe"],
                             "tr": tr / (len(eq) / 252)})
            res[meth] = r = {k: float(np.mean([x[k] for x in runs])) for k in runs[0]}
            lo, hi = min(x["yearly"] for x in runs), max(x["yearly"] for x in runs)
            L.append(f"  {meth:<8} {r['yearly'] * 100:>6.1f}% {r['y1'] * 100:>6.1f}% {r['y2'] * 100:>6.1f}% {r['s1']:>6.2f} "
                     f"{r['s2']:>6.2f} {r['worst'] * 100:>9.1f}% {r['tr']:>9.1f} {lo * 100:>7.1f}..{hi * 100:.1f}")
        def average(cols, meth):
            runs = []
            for off in (0, 5, 10, 15):
                eq, _, _ = simulate(px[cols], meth, cap, COST[m], FEE[m], m != "US", off)
                k = len(eq) // 2
                b, c = stat(eq.iloc[:k]), stat(eq.iloc[k:])
                runs.append({**stat(eq), "s1": b["sharpe"], "s2": c["sharpe"]})
            return {k: float(np.mean([x[k] for x in runs])) for k in runs[0]}
        i = res["index"]
        ok = [k for k in METHODS[1:] if res[k]["s1"] > i["s1"] and res[k]["s2"] > i["s2"]
              and res[k]["worst"] > i["worst"] and res[k]["yearly"] >= i["yearly"] - 0.01]
        decide[m] = max(ok, key=lambda k: res[k]["yearly"]) if ok else "index"
        if decide[m] != "index":
            for out in have[1:]:
                r = average([t for t in have if t != out], decide[m])
                good = (r["s1"] > i["s1"] and r["s2"] > i["s2"] and r["worst"] > i["worst"]
                        and r["yearly"] >= i["yearly"] - 0.01)
                L.append(f"  {decide[m]} without {out:<14} {r['yearly'] * 100:>5.1f}% a year, risk {r['s1']:.2f}/{r['s2']:.2f}, "
                         f"worst fall {r['worst'] * 100:.1f}%  {'still qualifies' if good else 'NO LONGER QUALIFIES'}")
        L += [f"  each fund alone, yearly: " + ", ".join(
              f"{t} {((px[t].iloc[-1] / px[t].iloc[260]) ** (252 / (len(px) - 261)) - 1) * 100:.1f}%" for t in have),
              f"  => {m}: {decide[m]}" + (f" (also qualified: {', '.join(k for k in ok if k != decide[m])})" if len(ok) > 1 else ""), ""]
    L.append("DECISIONS: " + "; ".join(f"{m} = {d}" for m, d in decide.items()))
    txt = "\n".join(L) + "\n"
    Path(args.out).write_text(txt)
    print(txt)
