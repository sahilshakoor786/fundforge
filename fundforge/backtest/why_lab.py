"""`why-lab`: why do traders and bots lose? Eight questions from the research, put to real prices.

Fixed before the first run. Shares: NIFTY 200 (today's list, each day only the most-traded ones) and the real past members of the
S&P 500. About 11 years; the older half is 'then', the newer half is 'now'. Anything new is only believed if, after costs,
it earned money in BOTH halves with a luck score (t) of at least 3 over the whole time and 2 in the newer half (about 30 tries).
"""
from __future__ import annotations

import math
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import Config
from ..pipeline import make_provider

VERSION = "why-lab v1"
POT = {"NSE": 10_000.0, "US": 100.0}
NAME = {"NSE": "India", "US": "US"}


def cost(m: str, same_day: bool, size: float, slip: float | None = None) -> float:
    """One buy and one sale of `size`, as a share of it. India: Zerodha's charges and taxes. US: Alpaca."""
    if m == "US":
        return 0.02 / size + 2 * (0.0003 if slip is None else slip)
    if same_day:
        b = min(20.0, 0.0003 * size) / size * 2 + 0.0000307 * 2
        return b * 1.18 + 0.00025 + 0.00003 + 2 * (0.0004 if slip is None else slip)
    return 0.002 + 0.00015 + 0.0000307 * 2 * 1.18 + 15.34 / size + 2 * (0.0005 if slip is None else slip)


def t(x) -> float:
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return float(x.mean() / x.std(ddof=1) * math.sqrt(len(x))) if len(x) > 2 and x.std() > 0 else 0.0


def pct(v: float, d: int = 2) -> str:
    return f"{v * 100:+.{d}f}%"


# ---------------------------------------------------------------- 1 how long to hold
def holding(o: np.ndarray, c: np.ndarray, el: np.ndarray, m: str, L: list, top: int = 10) -> None:
    L += [f"1. HOLDING TIME, {NAME[m]}: buy the 10 strongest or 10 weakest shares of the last period, hold for the same period.",
          "   'edge' = extra return over holding all the same shares, per trade; the better of the two was chosen on the older half.",
          f"   {'hold':<10}{'bought':>9}{'edge then':>11}{'edge now':>10}{'cost, small pot':>17}{'cost, 10x pot':>15}{'left now, small':>17}{'left now, 10x':>15}{'luck now':>10}"]
    T = len(c); half = T // 2
    for name, h in (("1 day", 1), ("1 week", 5), ("1 month", 21), ("3 months", 63), ("6 months", 126), ("1 year", 252)):
        res = {}
        for kind in ("strongest", "weakest"):
            ex, idx = [], []
            for i in range(max(h, 21), T - h - 1, max(1, h // 5)):
                past = c[i] / c[i - h] - 1; fut = o[i + 1 + h] / o[i + 1] - 1 if i + 1 + h < T else None
                if fut is None: break
                ok = el[i] & np.isfinite(past) & np.isfinite(fut) & (np.abs(fut) < 5)
                if ok.sum() < 40: continue
                w = np.where(ok)[0]; r = w[np.argsort(past[w])]; pick = r[-top:] if kind == "strongest" else r[:top]
                ex.append(fut[pick].mean() - fut[w].mean()); idx.append(i)
            ex, idx = np.array(ex), np.array(idx); res[kind] = (ex[idx < half], ex[idx >= half])
        k = max(res, key=lambda z: res[z][0].mean()); a, b = res[k]
        c1, c2 = cost(m, False, POT[m] / 3), cost(m, False, POT[m] * 10 / 3)
        luck = t(b) / math.sqrt(min(5, h) if h > 1 else 1)                      # starts overlap up to 5 times
        L.append(f"   {name:<10}{k:>9}{pct(a.mean()):>11}{pct(b.mean()):>10}{c1 * 100:>16.2f}%{c2 * 100:>14.2f}%{pct(b.mean() - c1):>17}{pct(b.mean() - c2):>15}{luck:>10.1f}")
    L.append("")


# ---------------------------------------------------------------- 2 and 3 gaps and yesterday's movers, same day
def gaps(o: np.ndarray, c: np.ndarray, el: np.ndarray, m: str, L: list, days) -> None:
    T = len(c); half = T // 2
    g = np.full_like(c, np.nan); g[1:] = o[1:] / c[:-1] - 1
    d = c / o - 1; ok = np.zeros_like(el); ok[1:] = el[:-1]; ok &= np.isfinite(g) & np.isfinite(d) & (np.abs(g) < 0.20) & (np.abs(d) < 0.25)
    L += [f"2. GAPS, {NAME[m]}: a share opens far from yesterday's close. What happens from the open to the close the same day?",
          f"   {'opens':<16}{'cases':>8}{'then':>9}{'now':>9}{'closes above open':>19}"]
    for lo, hi, name in ((-.2, -.05, "5% or more down"), (-.05, -.03, "3-5% down"), (-.03, -.02, "2-3% down"), (-.02, -.01, "1-2% down"),
                         (-.01, .01, "about flat"), (.01, .02, "1-2% up"), (.02, .03, "2-3% up"), (.03, .05, "3-5% up"), (.05, .2, "5% or more up")):
        z = ok & (g > lo) & (g <= hi); a, b = d[:half][z[:half]], d[half:][z[half:]]
        if len(a) > 20 and len(b) > 20:
            L.append(f"   {name:<16}{z.sum():>8,}{pct(a.mean()):>9}{pct(b.mean()):>9}{(d[z] > 0).mean():>18.0%}")
    size, extra = POT[m] / 3, 0.001 if m == "NSE" else 0.0005
    L += [f"   As a daily plan with the whole pot in up to 3 shares, costs {cost(m, True, size) + 2 * extra:.2%} a trade (the first minutes are dear to trade in):",
          f"   {'plan':<34}{'trades':>8}{'each before':>13}{'each after':>12}{'then, a year':>14}{'now, a year':>13}{'luck all':>10}{'luck now':>10}"]
    r1 = np.full_like(c, np.nan); r1[2:] = c[1:-1] / c[:-2] - 1
    r5 = np.full_like(c, np.nan); r5[6:] = c[5:-1] / c[:-6] - 1
    plans = [(f"buy the 3 biggest falls, {x:.0%}+", g, -x, -1, 1) for x in (.02, .03, .05)] + \
            [(f"sell short the 3 biggest jumps, {x:.0%}+", g, x, 1, -1) for x in (.02, .03, .05)] + \
            [("buy the 3 biggest jumps, 2%+", g, .02, 1, 1), ("buy yesterday's 3 worst", r1, 0, -1, 1), ("short yesterday's 3 best", r1, 0, 1, -1),
             ("buy the week's 3 worst", r5, 0, -1, 1), ("short the week's 3 best", r5, 0, 1, -1)]
    k = cost(m, True, size) + 2 * extra
    for name, sig, lim, side, pos in plans:
        day, each = np.zeros(T), []
        for i in range(7, T):
            z = np.where(ok[i] & np.isfinite(sig[i]) & (side * sig[i] >= abs(lim)))[0]
            if not len(z): continue
            pick = z[np.argsort(-side * sig[i][z])][:3]; r = pos * d[i][pick]; each.extend(r); day[i] = (r - k).sum() / 3
        if len(each) < 60: continue
        a, b = day[7:half], day[half:]
        L.append(f"   {name:<34}{len(each):>8,}{pct(np.mean(each)):>13}{pct(np.mean(each) - k):>12}{pct(a.mean() * 250, 0):>14}{pct(b.mean() * 250, 0):>13}{t(day[7:]):>10.1f}{t(b):>10.1f}")
    L.append("")


# ---------------------------------------------------------------- 4 luck
def luck(o: np.ndarray, c: np.ndarray, el: np.ndarray, m: str, L: list, fund: pd.Series, rng) -> None:
    d = (c / o - 1)[-750:][el[-750:]]; d = d[np.isfinite(d) & (np.abs(d) < .25)]; d = d - d.mean()
    k = cost(m, True, POT[m]); N = 4000
    L += [f"4. LUCK, {NAME[m]}: {N:,} bots that only flip coins (real price moves, no skill), each trade costs {k:.2%}. How many show a profit?",
          f"   {'trades a day':<24}{'after 3 days':>14}{'after 1 month':>15}{'after 1 year':>14}{'typical result after 1 month':>30}"]
    for n in (1, 5, 20, 90):
        out, typical = [], 0.0
        for days in (3, 21, 250):
            tr = n * days
            if tr <= 400: x = np.log1p(np.clip(rng.choice(d, (N, tr)) / math.sqrt(n) - k, -.9, None)).sum(1)
            else:
                s = np.log1p(np.clip(rng.choice(d, 200_000) / math.sqrt(n) - k, -.9, None)); x = rng.normal(s.mean() * tr, s.std() * math.sqrt(tr), N)
            out.append((x > 0).mean()); typical = math.expm1(np.median(x)) if days == 21 else typical
        L.append(f"   {n:<24}{out[0]:>14.0%}{out[1]:>15.0%}{out[2]:>14.1%}{pct(typical, 0):>30}")
    f = fund.to_numpy(float); L.append(f"   {'just holding the fund':<24}" + "".join(f"{(f[n:] > f[:-n]).mean():>{w}.0%}" for n, w in ((3, 14), (21, 15), (250, 14)))
                                       + f"{pct(np.median(f[21:] / f[:-21] - 1), 1):>30}"); L.append("")


# ---------------------------------------------------------------- 5 exits
def exits(o, h, l, c, el, m: str, L: list) -> None:
    T, n = len(c), 21; rules = [("no stop, sell after a month", None, None, None), ("stop at -2%", .02, None, None), ("stop at -5%", .05, None, None),
        ("stop at -10%", .10, None, None), ("take profit at +3%", None, .03, None), ("stop -5%, take +10%", .05, .10, None), ("trailing stop 5%", None, None, .05)]
    L += [f"5. EXITS, {NAME[m]}: buy any followed share, hold up to a month. Do stops and quick profits help? (before costs)",
          f"   {'rule':<30}{'won':>6}{'average win':>13}{'average loss':>14}{'days held':>11}{'each trade':>12}{'then':>9}{'now':>9}"]
    st = [(i, j) for i in range(25, T - n - 1, 21) for j in np.where(el[i])[0] if np.isfinite(o[i + 1:i + 1 + n, j]).all() and np.isfinite(l[i + 1:i + 1 + n, j]).all() and o[i + 1, j] > 0]
    I, J = np.array([s[0] for s in st]), np.array([s[1] for s in st])
    if len(I) > 40_000: keep = np.linspace(0, len(I) - 1, 40_000).astype(int); I, J = I[keep], J[keep]
    b = o[I + 1, J]; O, H, Lo, C = (np.stack([a[I + 1 + q, J] / b for q in range(n)], 1) for a in (o, h, l, c))
    sane = (np.nanmax(H, 1) < 3) & (np.nanmin(Lo, 1) > .2); O, H, Lo, C, I = O[sane], H[sane], Lo[sane], C[sane], I[sane]
    for name, stop, take, trail in rules:
        res, held, live = np.full(len(O), np.nan), np.full(len(O), n), np.ones(len(O), bool); peak = np.ones(len(O))
        for q in range(n):
            lv = np.full(len(O), -np.inf)
            if stop: lv = np.full(len(O), 1 - stop)
            if trail: lv = np.maximum(lv, peak * (1 - trail))
            hit = live & (Lo[:, q] <= lv); res[hit] = np.minimum(lv, O[:, q] if q else lv)[hit]; held[hit] = q + 1; live &= ~hit     # a bad day counts as the stop first
            if take: hit = live & (H[:, q] >= 1 + take); res[hit] = np.maximum(1 + take, O[:, q])[hit]; held[hit] = q + 1; live &= ~hit
            peak = np.maximum(peak, H[:, q])
        res[live] = C[live, -1]; r = res - 1; z = I < T // 2
        L.append(f"   {name:<30}{(r > 0).mean():>6.0%}{pct(r[r > 0].mean(), 1):>13}{pct(r[r <= 0].mean(), 1):>14}{held.mean():>11.0f}{pct(r.mean()):>12}{pct(r[z].mean()):>9}{pct(r[~z].mean()):>9}")
    L.append("")


# ---------------------------------------------------------------- 6 night and day, 7 switching, 8 size
def night(f: pd.DataFrame, name: str, k: float, L: list) -> None:
    o, c = f["open"].to_numpy(float), f["close"].to_numpy(float); n, d = o[1:] / c[:-1] - 1, c[1:] / o[1:] - 1
    ok = np.isfinite(n) & np.isfinite(d) & (np.abs(n) < .15) & (np.abs(d) < .15); n, d = n[ok], d[ok]; y = len(n) / 250
    g = lambda x: math.exp(np.log1p(np.clip(x, -.9, None)).sum() / y) - 1
    L.append(f"   {name:<32}since {f.index[0]:%Y}: held always {pct(g((1 + n) * (1 + d) - 1), 1)} a year; only by night {pct(g(n), 1)}, only by day {pct(g(d), 1)}; "
             f"by day after costs {pct(g(d - k), 1)}")


def switching(px: pd.DataFrame, L: list) -> None:
    me = px.groupby([px.index.year, px.index.month]).tail(1); r = me.pct_change().shift(-1); cash = 0.055 / 12; fee = 0.0015 + 15.34 / 10_000
    ends = len(me) - 1; s0 = 18; half = s0 + (ends - s0) // 2
    show = lambda name, x: L.append(f"   {name:<34}{pct(np.prod(1 + x) ** (12 / len(x)) - 1, 1):>9}{pct(np.prod(1 + x[:half - s0]) ** (12 / (half - s0)) - 1, 1):>9}"
        f"{pct(np.prod(1 + x[half - s0:]) ** (12 / (len(x) - half + s0)) - 1, 1):>9}{pct((np.cumprod(1 + x) / np.maximum.accumulate(np.cumprod(1 + x)) - 1).min(), 0):>12}")
    L += [f"7. MONTHLY SWITCHING, India, {me.index[s0]:%b %Y} to {me.index[-1]:%b %Y}: hold NIFTY 50 or gold, whichever did better, or cash if both did badly (after costs, Rs 10,000)",
          f"   {'plan':<34}{'a year':>9}{'then':>9}{'now':>9}{'worst fall':>12}"]
    for lb in (6, 9, 12, 15, 18):
        now, x = None, []
        for i in range(s0, ends):
            past = me[["NIFTYBEES.NS", "GOLDBEES.NS"]].iloc[i] / me[["NIFTYBEES.NS", "GOLDBEES.NS"]].iloc[i - lb] - 1
            pick = past.idxmax() if past.max() > cash * lb else "cash"
            x.append((cash if pick == "cash" else r[pick].iloc[i]) - (fee if pick != now else 0)); now = pick
        show(f"look back {lb} months", np.array(x))
    show("just hold NIFTY 50", r["NIFTYBEES.NS"].iloc[s0:ends].to_numpy()); show("just hold gold", r["GOLDBEES.NS"].iloc[s0:ends].to_numpy())
    show("the bot's 3-fund mix", r[["NIFTYBEES.NS", "JUNIORBEES.NS", "GOLDBEES.NS"]].iloc[s0:ends].mean(axis=1).to_numpy() - 3 * fee / 3 / 12); L.append("")


def size_table(L: list) -> None:
    L += ["8. COSTS A YEAR, India, as a share of your money (whole pot bought and sold each time)", f"   {'how often':<26}{'Rs 10,000':>12}{'Rs 1 lakh':>12}{'Rs 10 lakh':>12}"]
    for name, n, sd in (("once a year", 1, False), ("every month", 12, False), ("every week", 50, False), ("once a day, same-day", 250, True),
                        ("5 times a day", 1250, True), ("90 times a day", 22_500, True)):
        L.append(f"   {name:<26}" + "".join(f"{(1 - (1 - cost('NSE', sd, s)) ** n) * 100:>11.1f}%" for s in (1e4, 1e5, 1e6)))
    L.append("")


def cmd_why_lab(cfg: Config, args) -> None:
    from .pattern_lab import market_data
    prov, today, rng = make_provider(cfg), pd.Timestamp(date.today()), np.random.default_rng(7)
    L = [f"=== {VERSION} ===", (__doc__ or "").split("\n\n")[1].strip(), ""]
    px = {}
    for s, start in (("SPY", "1993-02-01"), ("NIFTYBEES.NS", "2009-01-05"), ("GOLDBEES.NS", "2009-01-05"), ("JUNIORBEES.NS", "2009-01-05")):
        d = prov.history([s], pd.Timestamp(start).date(), today.date()).get(s)
        if d is not None: px[s] = d
    out = Path(args.out)
    for m in ("NSE", "US"):
        try:
            panel, bench, elig = market_data(cfg, m, 11)
        except Exception as e:
            L.append(f"{m}: no prices ({type(e).__name__}: {e})"); continue
        cols = panel["close"].columns; ix = panel["close"].index
        o, h, l, c = (panel[k].reindex(index=ix, columns=cols).to_numpy(float) for k in ("open", "high", "low", "close"))
        el = elig.reindex(index=ix, columns=cols).fillna(False).to_numpy(bool)
        L.append(f"##### {NAME[m]}: {len(cols)} shares, {ix[0]:%d %b %Y} to {ix[-1]:%d %b %Y}"); L.append("")
        for f in (lambda: holding(o, c, el, m, L), lambda: gaps(o, c, el, m, L, ix), lambda: luck(o, c, el, m, L, px["SPY" if m == "US" else "NIFTYBEES.NS"]["close"].dropna(), rng),
                  lambda: exits(o, h, l, c, el, m, L)):
            try: f()
            except Exception as e: L.append(f"   failed: {type(e).__name__}: {e}")
            out.write_text("\n".join(L) + "\n")
        del panel, elig, o, h, l, c, el
    L.append("6. NIGHT AND DAY: a day trader is out at night")
    for s, nm, k in (("SPY", "US, S&P 500 fund", cost("US", True, 100, .0001)), ("NIFTYBEES.NS", "India, NIFTY 50 fund", cost("NSE", True, 1e4, .0002))):
        if s in px: night(px[s].dropna(subset=["open", "close"]), nm, k, L)
    L.append("")
    try: switching(pd.DataFrame({s: px[s]["close"] for s in px if s != "SPY"}).dropna(), L)
    except Exception as e: L.append(f"switching failed: {type(e).__name__}: {e}")
    size_table(L); L.append("done")
    out.write_text("\n".join(L) + "\n"); print("\n".join(L))
