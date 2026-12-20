"""`dip-study`: does buying a big company right after a panic drop pay?

For every stock the bot follows (US, India, Hong Kong; ~6 years of prices), find
"panic drops": the stock fell at least X% versus its index within 5 trading days.
Then measure what happened next if we bought at the next open: return vs the
index after 5, 10 and 20 trading days, after costs, and how much further it
fell first (the pain you sit through). Compared across drop sizes, and against
buying a random day (to see if dips are actually special).
"""
from __future__ import annotations

import math
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from ..data.prices import YFinanceProvider
from ..data.universe import UNIVERSES

MARKETS = {"US": ("us_large", "SPY", 0.0010), "NSE": ("nse_large", "^NSEI", 0.0035), "HK": ("hk_china", "^HSI", 0.0030)}
DROPS = [0.10, 0.15, 0.20, 0.30]


def dip_events(px: pd.DataFrame, bx: pd.DataFrame, drop: float, cooloff: int = 20) -> list[int]:
    c = px["close"].values
    b = bx.reindex(px.index).ffill()["close"].values
    out, last = [], -10 ** 9
    for i in range(6, len(c) - 21):
        rel = (c[i] / c[i - 5]) / (b[i] / b[i - 5]) - 1
        if rel <= -drop and i - last > cooloff:
            out.append(i)
            last = i
    return out


def forward(px, bx, i, cost):
    o, c, lo = px["open"].values, px["close"].values, px["low"].values
    b = bx.reindex(px.index).ffill()
    bo, bc = b["open"].values, b["close"].values
    j0 = i + 1                                    # buy at the next day's open
    r = {}
    for n in (5, 10, 20):
        j = j0 + n - 1
        r[f"r{n}"] = (c[j] / o[j0] - 1) - (bc[j] / bo[j0] - 1) - cost
    r["worst_after"] = lo[j0:j0 + 20].min() / o[j0] - 1
    return r


def cmd_dip_study(cfg, args) -> None:
    prov = YFinanceProvider(Path(cfg.resolve(cfg.get("data.cache_dir", "data/cache"))), chunk=40, pause_s=1.0)
    start = date.today() - timedelta(days=365 * 6)
    rows, rand = [], []
    rng = np.random.default_rng(0)
    for m, (uni, bench, cost) in MARKETS.items():
        tick = list(UNIVERSES[uni])
        hist = prov.history(tick + [bench], start)
        bx = hist.get(bench)
        if bx is None:
            continue
        for t in tick:
            px = hist.get(t)
            if px is None or len(px) < 300:
                continue
            for d in DROPS:
                for i in dip_events(px, bx, d):
                    rows.append(dict(market=m, ticker=t, date=px.index[i], drop=d, **forward(px, bx, i, cost)))
            for i in rng.choice(np.arange(10, len(px) - 22), 30, replace=False):
                rand.append(dict(market=m, **forward(px, bx, int(i), cost)))
    df, rd = pd.DataFrame(rows), pd.DataFrame(rand)
    L = ["=== dip-study v1 ===", "Buy at the next open after a stock fell X% or more vs its index within 5 days.",
         "r5/r10/r20 = return vs the index after 5/10/20 trading days, AFTER costs. t above +2 = unlikely luck.",
         "worst = average deepest fall below the buy price within the next 20 days (the pain).", ""]

    def line(name, g):
        parts = [f"{name:<34} n={len(g):>4}"]
        for n in (5, 10, 20):
            x = g[f"r{n}"].dropna()
            t = x.mean() / (x.std(ddof=1) / math.sqrt(len(x))) if len(x) > 2 and x.std() > 0 else float("nan")
            parts.append(f"r{n} {x.mean() * 100:+.2f}% (t {t:+.1f}, win {(x > 0).mean() * 100:.0f}%)")
        parts.append(f"worst {g['worst_after'].mean() * 100:+.1f}%")
        return "  ".join(parts)

    if len(df):
        for m in MARKETS:
            for d in DROPS:
                g = df[(df.market == m) & (df["drop"] == d)]
                if len(g) >= 5:
                    L.append(line(f"{m} drop >= {int(d * 100)}% in 5 days", g))
            r = rd[rd.market == m]
            if len(r):
                L.append(line(f"{m} random day (for comparison)", r))
            L.append("")
        L.append("Biggest drops (most recent first):")
        big = df[df["drop"] == DROPS[-1]].sort_values("date", ascending=False).head(15)
        for x in big.itertuples():
            L.append(f"  {x.date:%Y-%m-%d} {x.ticker:<14} r20 {x.r20 * 100:+.1f}%  worst {x.worst_after * 100:+.1f}%")
    txt = "\n".join(L) + "\n"
    Path(args.out).write_text(txt)
    print(txt)
