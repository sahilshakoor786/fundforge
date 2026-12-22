"""`loss-lab`: how often does money invested in the bot's own funds show a loss, by how long you wait?

Every possible starting day in the fund's history, dividends included, before fees. Also: does a bad start
say anything about the next month? (Nothing is chosen from this; it only shows what is normal.)
"""
from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import Config
from ..pipeline import make_provider

VERSION = "loss-lab v1"
HOLD = [("1 day", 1), ("3 days", 3), ("1 week", 5), ("1 month", 21), ("3 months", 63), ("1 year", 252), ("3 years", 756), ("5 years", 1260)]


def yearly_mix(px: pd.DataFrame) -> pd.Series:
    """Equal shares of every fund, put back to equal once a year."""
    r = px.pct_change().fillna(0).to_numpy()
    w, out, v = np.full(px.shape[1], 1 / px.shape[1]), [], 1.0
    for i in range(len(r)):
        if i % 252 == 0:
            w = np.full(px.shape[1], v / px.shape[1])
        w = w * (1 + r[i])
        v = w.sum()
        out.append(v)
    return pd.Series(out, index=px.index)


def table(p: pd.Series) -> list[tuple]:
    a = p.to_numpy(float)
    out = []
    for name, n in HOLD:
        if len(a) > n + 250:
            r = a[n:] / a[:-n] - 1
            out.append((name, float((r < 0).mean()), float(np.median(r)), float(r.min())))
    return out


def after_bad_start(p: pd.Series, n: int = 2, fall: float = -0.01, ahead: int = 21) -> tuple:
    a = p.to_numpy(float)
    past, nxt = a[n:-ahead] / a[:-n - ahead] - 1, a[n + ahead:] / a[n:-ahead] - 1
    bad = past <= fall
    return float(nxt[bad].mean()), float((nxt[bad] < 0).mean()), float(nxt.mean()), float((nxt < 0).mean()), int(bad.sum())


def cmd_loss_lab(cfg: Config, args) -> None:
    prov, today = make_provider(cfg), pd.Timestamp(date.today())
    L = [f"=== {VERSION} ===", __doc__.strip(), ""]

    def get(names, start):
        h = prov.history(names, start, date.today())
        return pd.DataFrame({t: h[t]["close"] for t in names if t in h}).sort_index().loc[lambda d: d.index < today]
    ind = get(["NIFTYBEES.NS", "JUNIORBEES.NS", "GOLDBEES.NS"], date(2002, 1, 1))
    us = get(["SPY"], date(1993, 1, 1))
    series = {"India: NIFTY 50 fund": (ind["NIFTYBEES.NS"].dropna(), 10_000, "Rs"),
              "India: mix of 3 funds (from 6 Jan)": (yearly_mix(ind.ffill(limit=5).dropna()), 10_000, "Rs"),
              "US: S&P 500 fund (from tonight)": (us["SPY"].dropna(), 200, "$")}
    for name, (p, cap, cur) in series.items():
        r = p.pct_change().dropna()
        L += [f"{name}: {p.index[0].date()} to {p.index[-1].date()}",
              f"  on {cur} {cap:,}: average day {cur} {r.mean() * cap:+,.2f}, normal daily swing up or down {cur} {r.abs().mean() * cap:,.2f}",
              f"  {'held for':<10} {'shows a loss':>12} {'middle result':>14} {'worst':>8}"]
        L += [f"  {n:<10} {lo * 100:>11.0f}% {md * 100:>+13.1f}% {w * 100:>+7.0f}%" for n, lo, md, w in table(p)]
        b = after_bad_start(p)
        L += [f"  after losing 1% or more in 2 days ({b[4]} times): next month {b[0] * 100:+.1f}% on average, loss {b[1] * 100:.0f}% of the time; "
              f"any month: {b[2] * 100:+.1f}%, loss {b[3] * 100:.0f}%", ""]
    txt = "\n".join(L) + "END\n"
    Path(args.out).write_text(txt)
    print(txt)
