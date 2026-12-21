"""`luck-check`: which parts of daily price moves are pure chance, and which parts repeat?

For each market's index and its stocks, ~10 years of real daily prices:
  - Does today's DIRECTION (up or down) tell you tomorrow's direction?
  - Does today's SIZE of move (calm or jumpy) tell you tomorrow's size?
  - After 3 up days in a row, is a 4th more likely? After 3 down days, is a bounce more likely?
  - After a big drop (-2% or worse), what happens next day?
  - Is any weekday better than the others?
  - Does a jumpy month predict a jumpy next month?
A result counts as a real pattern only if it is far bigger than chance (about 2 standard errors).
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import Config
from .pattern_lab import market_data

VERSION = "luck-check v2"


def _corr_lag(x: pd.Series) -> tuple[float, int]:
    x = x.dropna()
    a, b = x.iloc[:-1].to_numpy(), x.iloc[1:].to_numpy()
    return float(np.corrcoef(a, b)[0, 1]), len(a)


def _verdict(stat: float, se: float) -> str:
    z = stat / se if se > 0 else 0.0
    return ("REAL pattern" if abs(z) >= 2 else "chance (no pattern)") + f"  [{z:+.1f} x chance]"


def bounce_halves(r: pd.Series, drop: float = -0.02, cost: float = 0.001) -> str:
    """Buy the index at the close of a -2% day, sell at the next close, in each half of the years
    separately, after a round-trip cost. A real pattern should hold in BOTH halves."""
    r = r.dropna()
    mid = r.index[len(r) // 2]
    out = []
    for name, part in (("first half", r[r.index < mid]), ("second half", r[r.index >= mid])):
        nx = part.shift(-1)[part < drop].dropna()
        if len(nx) < 10:
            out.append(f"{name}: too few ({len(nx)})")
            continue
        net = nx - cost
        z = net.mean() / (part.std() / math.sqrt(len(nx)))
        out.append(f"{name} {part.index[0].year}-{part.index[-1].year}: {len(nx)} times, next day "
                   f"{net.mean() * 100:+.2f}% after cost, up {(nx > 0).mean() * 100:.0f}% of times [{z:+.1f}x chance]")
    return "bounce by halves -> " + " | ".join(out)


def index_checks(r: pd.Series) -> list[str]:
    r = r.dropna()
    n = len(r)
    L = []
    up = (r > 0).mean()
    L.append(f"  up days: {up * 100:.1f}% of {n} days (coin = 50%)  -> "
             + _verdict(up - 0.5, 0.5 / math.sqrt(n)))
    c, k = _corr_lag(r)
    L.append(f"  today's direction -> tomorrow's direction: link {c:+.3f}  -> " + _verdict(c, 1 / math.sqrt(k)))
    c, k = _corr_lag(r.abs())
    L.append(f"  today's SIZE of move -> tomorrow's size:   link {c:+.3f}  -> " + _verdict(c, 1 / math.sqrt(k)))
    up3 = (r > 0) & (r.shift(1) > 0) & (r.shift(2) > 0)
    nxt = (r.shift(-1) > 0)[up3].dropna()
    if len(nxt) > 30:
        p = nxt.mean()
        L.append(f"  after 3 up days, next day up: {p * 100:.1f}% of {len(nxt)} times (all days {up * 100:.1f}%)  -> "
                 + _verdict(p - up, math.sqrt(up * (1 - up) / len(nxt))))
    dn3 = (r < 0) & (r.shift(1) < 0) & (r.shift(2) < 0)
    nxt = (r.shift(-1) > 0)[dn3].dropna()
    if len(nxt) > 30:
        p = nxt.mean()
        L.append(f"  after 3 down days, next day up: {p * 100:.1f}% of {len(nxt)} times  -> "
                 + _verdict(p - up, math.sqrt(up * (1 - up) / len(nxt))))
    big = r < -0.02
    nx = r.shift(-1)[big].dropna()
    if len(nx) > 20:
        L.append(f"  after a -2% day ({len(nx)} times): next day average {nx.mean() * 100:+.2f}% vs normal "
                 f"{r.mean() * 100:+.2f}%  -> " + _verdict(nx.mean() - r.mean(), r.std() / math.sqrt(len(nx))))
        L.append(f"     ...but the next day's swing is {nx.abs().mean() / r.abs().mean():.1f}x a normal day's (risk stays high)")
        L.append("     " + bounce_halves(r))
    wd = r.groupby(r.index.dayofweek)
    names = "Mon Tue Wed Thu Fri".split()
    best = max(wd.groups, key=lambda d: wd.get_group(d).mean())
    g = wd.get_group(best)
    L.append(f"  best weekday {names[best] if best < 5 else best}: {g.mean() * 100:+.3f}% vs all days "
             f"{r.mean() * 100:+.3f}%  -> " + _verdict(g.mean() - r.mean(), r.std() / math.sqrt(len(g)))
             + "  (best of 5 tried, so even 2x chance is weak)")
    mv = r.groupby([r.index.year, r.index.month]).std().dropna()
    c, k = _corr_lag(mv)
    L.append(f"  jumpy month -> jumpy next month: link {c:+.2f}  -> " + _verdict(c, 1 / math.sqrt(k)))
    return L


def stock_checks(close: pd.DataFrame, elig: pd.DataFrame) -> list[str]:
    r = close.pct_change(fill_method=None).where(elig.shift(1).fillna(False).astype(bool))
    dirs, sizes = [], []
    for t in r.columns:
        x = r[t].dropna()
        if len(x) < 500:
            continue
        dirs.append(_corr_lag(x)[0])
        sizes.append(_corr_lag(x.abs())[0])
    d, s = np.array(dirs), np.array(sizes)
    return [f"  {len(d)} stocks, each on its own:",
            f"    direction -> next day's direction: average link {d.mean():+.3f}; "
            f"{(np.abs(d) > 2 / math.sqrt(2500)).mean() * 100:.0f}% of stocks beyond chance (some always are by luck)",
            f"    size -> next day's size: average link {s.mean():+.3f}; "
            f"{(s > 2 / math.sqrt(2500)).mean() * 100:.0f}% of stocks show it"]


def cmd_luck_check(cfg: Config, args) -> None:
    markets = [m for m in ("NSE", "US", "HK") if cfg.get(f"markets.{m}.enabled")]
    L = [f"=== {VERSION} ===",
         "Which parts of daily moves repeat, and which are pure chance? ~10 years of real daily prices.",
         "'x chance' = how many times bigger than chance the result is. 2x or more = a REAL pattern.", ""]
    for m in markets:
        panel, bench, elig = market_data(cfg, m, int(getattr(args, "years", 11)))
        L.append(f"{m} index:")
        L += index_checks(bench.pct_change(fill_method=None))
        L += stock_checks(panel["close"], elig)
        L.append("")
        print("\n".join(L[-14:]), flush=True)
    txt = "\n".join(L) + "\n"
    Path(args.out).write_text(txt)
    print(txt)
