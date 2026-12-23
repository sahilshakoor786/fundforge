"""`why-check`: a second look at the two best leads of why-lab (chosen after seeing it, so this can only weaken them).

Lead 1, India: shares that open 3% or more down recover by the close. By year, how much hangs on a few days, whether the pot beats
the fund, and on real 5-minute prices whether anyone could still buy near the open.
Lead 2: the 10 strongest shares of the last 3 or 12 months keep going. By year, against holding all the same shares.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from .why_lab import POT, cost, pct, t

VERSION = "why-check v1"


def cmd_why_check(cfg, args) -> None:
    from ..quick import MORE, fetch, to_days
    from .pattern_lab import market_data
    L, out = [f"=== {VERSION} ===", (__doc__ or "").split("\n\n")[1].strip(), ""], Path(args.out)
    for m in ("NSE", "US"):
        panel, bench, elig = market_data(cfg, m, 11)
        ix, cols = panel["close"].index, panel["close"].columns
        o, c = (panel[k].reindex(index=ix, columns=cols).to_numpy(float) for k in ("open", "close")); el = elig.reindex(index=ix, columns=cols).fillna(False).to_numpy(bool)
        yr = ix.year.to_numpy(); T = len(c)
        if m == "NSE":
            g = np.full_like(c, np.nan); g[1:] = o[1:] / c[:-1] - 1; d = c / o - 1
            ok = np.zeros_like(el); ok[1:] = el[:-1]; ok &= np.isfinite(g) & np.isfinite(d) & (np.abs(g) < .2) & (np.abs(d) < .25)
            k = cost(m, True, POT[m] / 3) + .002; day, n = np.zeros(T), np.zeros(T, int)
            for i in range(7, T):
                z = np.where(ok[i] & (g[i] <= -.03))[0]; p = z[np.argsort(g[i][z])][:3]; n[i] = len(p); day[i] = (d[i][p] - k).sum() / 3
            L.append("India, buy the 3 biggest falls of 3%+ at the open, sell at the close, after costs:")
            L += [f"   {y}: {n[yr == y].sum():>4} trades, pot {pct(day[yr == y].sum(), 1):>7}" for y in sorted(set(yr))]
            s = np.sort(day)[::-1]; L += [f"   all years {pct(day.sum(), 0)}; the best 10 days alone made {pct(s[:10].sum(), 0)}; without them {pct(s[10:].sum(), 0)}", ""]
        for h, nm in ((63, "3 months"), (252, "12 months")):
            rows = {}
            for i in range(h, T - 22, 21):
                past, fut = c[i] / c[i - h] - 1, o[i + 22] / o[i + 1] - 1 if i + 22 < T else None
                if fut is None: break
                w = np.where(el[i] & np.isfinite(past) & np.isfinite(fut) & (np.abs(fut) < 3))[0]
                if len(w) >= 40: rows.setdefault(yr[i + 1], []).append(fut[w[np.argsort(-past[w])][:10]].mean() - fut[w].mean())
            a = np.concatenate([rows[y] for y in rows])
            L += [f"{'India' if m == 'NSE' else 'US'}, 10 strongest of the last {nm}, held a month, extra over all the same shares, before costs:",
                  "   " + "; ".join(f"{y} {pct(sum(rows[y]), 0)}" for y in rows), f"   average month {pct(a.mean())}, luck test {t(a):.1f}, months ahead {(a > 0).mean():.0%}", ""]
        out.write_text("\n".join(L) + "\n"); del panel, elig, o, c, el
    res = []
    for s in MORE["INDIA"]:
        try: days = to_days(fetch(s, "60d"), "INDIA")
        except Exception: continue
        prev = None
        for dt in sorted(days):
            b = days[dt]
            if prev and b[0][0] == 555 and len(b) > 60 and b[0][1] / prev - 1 <= -.02: res.append((b[0][1] / prev - 1, b[-1][4] / b[0][1] - 1, b[-1][4] / b[0][4] - 1, b[-1][4] / b[2][4] - 1, dt))
            prev = b[-1][4]
        time.sleep(1)
    L.append("India, last 60 days, 5-minute prices, shares that opened 2% or more down:")
    if res:
        r = np.array([x[:4] for x in res], float)
        L += [f"   {len(r)} cases on {len({x[4] for x in res})} days; to the close: from the first price {pct(r[:, 1].mean())}, bought after 5 minutes {pct(r[:, 2].mean())}, after 15 minutes {pct(r[:, 3].mean())}; costs about 0.39%"]
        z = r[:, 0] <= -.03
        if z.sum(): L.append(f"   3% or more down: {z.sum()} cases; {pct(r[z, 1].mean())}, {pct(r[z, 2].mean())}, {pct(r[z, 3].mean())}")
    L.append("done"); out.write_text("\n".join(L) + "\n"); print("\n".join(L))
