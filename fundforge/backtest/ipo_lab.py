"""`ipo-lab`: the one place Indian rules favour a small account.

Every main-board IPO keeps a share for people applying for up to Rs 2 lakh. When too many apply, winners are
drawn by lottery and each gets ONE lot (about Rs 15,000), so a rich investor has no better odds than a small
one. Until the draw the money stays in your own bank account, only blocked for about 2-3 days.

What one application is worth = chance of being drawn x (listing-day opening gain on one lot - selling costs).
The chance is the real one: lots given out / people who applied, from the registrar's figures.

Rules compared (fixed before the category data was read; I had already seen that hot IPOs open higher):
  all        apply to every main-board IPO
  qib10      apply only if big funds (QIB) bid for at least 10 times their shares
  qib50      ... at least 50 times
  uncrowded  big funds at least 10 times AND at least 3 times as keen as small investors
Best rule by average value per application on IPOs listed up to 2025, then ONE test on 2026.
Passes if in 2026 the average application made money after costs, with t >= 2.

Account test: Rs 15,000, one application at a time, applied on the closing day, sold at the listing-day open,
5,000 replays of the lottery. Costs: Rs 16 per sale + 0.4% of the sale.
Known weak spot: the final big-fund number appears around 5 pm on the closing day; at 3 pm, when you must
decide, it is usually lower. JSW group IPOs are left out (Sahil works there).

Data: ipoguru.in (its robots.txt allows this), one page every 3 seconds, each page fetched once and kept.
v3: works only from the pages already saved. The site answered "too many requests" after about 290 pages, so
nothing more is fetched (nine 2026 IPOs missed during an outage stay out; three of them opened 60-75% up, so
leaving them out makes 2026 look worse, not better). IPOs not listed yet are no longer read as listed.
v4: same rules and decision; adds two checks on the winner (without its 3 best IPOs, and after 20% tax).
"""
from __future__ import annotations

import html
import json
import math
import re
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

VERSION = "ipo-lab v4"
SITE = "https://www.ipoguru.in"
UA = "FundForge/1.0 (personal research; +https://github.com/sahilshakoor786/fundforge)"
FEE, PCT = 16.0, 0.004
RULES = {"all": lambda d: d.qib >= 0, "qib10": lambda d: d.qib >= 10, "qib50": lambda d: d.qib >= 50,
         "uncrowded": lambda d: (d.qib >= 10) & (d.qib >= 3 * d.retail)}
N = r"([\d,]+(?:\.\d+)?)"


class Blocked(Exception):
    pass


def text_of(h: str) -> str:
    h = re.sub(r"(?s)<(script|style)\b.*?</\1>", " ", h)
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", h))).strip()


def num(s: str) -> float:
    return float(s.replace(",", ""))


def parse_list(page: str) -> list[dict]:
    """Rows of the 'listed' tables: link, listing date, issue price, listing price."""
    out = []
    for tr in re.findall(r"(?s)<tr\b.*?</tr>", page):
        a = re.search(r'href="[^"]*/ipo/([a-z0-9-]+)"', tr)
        t = text_of(tr)
        d = re.search(r"(\d{1,2} [A-Z][a-z]{2},? \d{4})", t)
        if not a or not d:
            continue
        price = [num(x) for x in re.findall(r"₹\s*" + N + r"(?!\s*Cr)", t[d.end():])]
        if len(price) < 2:                                   # some layouts drop the rupee sign
            price = [num(x) for x in re.findall(r"(?<![\d.+-])" + N + r"(?![\d.]*\s*(?:%|x|×|Cr))", t[d.end():])]
        if len(price) >= 2 and price[0] > 0 and price[1] > 0:
            out.append({"slug": a.group(1), "listed": datetime.strptime(d.group(1).replace(",", ""), "%d %b %Y"),
                        "issue": price[0], "open": price[1]})
    return out


def parse_subs(page: str) -> dict | None:
    t = text_of(page)
    m = re.search(rf"subscribed {N} ?(?:times|x) when bidding closed on (\d{{1,2}} [A-Z][a-z]{{2}} \d{{4}}) ?: ?"
                  rf"QIB {N}x, NII {N}x, Retail {N}x", t)
    if not m:
        return None
    r = {"total": num(m.group(1)), "closed": m.group(2), "qib": num(m.group(3)), "nii": num(m.group(4)),
         "retail": num(m.group(5))}
    odds = re.search(rf"~ ?{N}% chance per PAN", t)
    lot = re.search(rf"1 lot \(₹ ?{N}\)", t)
    r["odds"] = min(1.0, num(odds.group(1)) / 100) if odds else (1.0 if r["retail"] <= 1 else 1 / r["retail"])
    r["odds_real"] = bool(odds)
    r["lot"] = num(lot.group(1)) if lot else None
    return r


class Pages:
    """Slow, cached reader. Stops at once if the site says no."""

    def __init__(self, folder: Path, pause: float = 3.0):
        import requests
        self.dir, self.pause = folder, pause
        folder.mkdir(parents=True, exist_ok=True)
        self.s = requests.Session()
        self.s.headers["User-Agent"] = UA

    def get(self, path: str) -> str:
        r = self.s.get(SITE + path, timeout=40)
        time.sleep(self.pause)
        if r.status_code in (401, 403, 429, 503):
            raise Blocked(f"{r.status_code} on {path}")
        r.raise_for_status()
        return r.text


def collect(folder: Path, since: int, log=print) -> pd.DataFrame:
    store = folder / "ipos.json"
    have: dict[str, dict] = json.loads(store.read_text()) if store.exists() else {}
    if len(have) >= 200:                                      # enough saved: never ask the site again
        d = pd.DataFrame(have.values())
        d.attrs["note"] = ""
        return d
    pg = Pages(folder)
    note = ""
    try:
        rows, page = [], 1
        while page <= 42:
            h = pg.get("/mainboard-ipos" + (f"?page={page}" if page > 1 else ""))
            got = parse_list(h)
            if page == 1 and not got:
                i = h.find("/ipo/")
                (folder / "sample.txt").write_text(h[max(0, i - 1500):i + 4000])
                note = "the list page could not be read (layout)"
            rows += got
            if not got or min(r["listed"] for r in got).year < since:
                break
            page += 1
        todo = {r["slug"]: r for r in rows if r["listed"].year >= since and "jsw" not in r["slug"]}
        log(f"{len(todo)} listed IPOs found on {page} pages")
        order = sorted(todo.items(), key=lambda kv: kv[1]["listed"], reverse=True)
        down = 0
        for i, (slug, r) in enumerate(order + order):         # second round: only what failed the first time
            if slug in have:
                continue
            try:
                s = parse_subs(pg.get(f"/ipo-subscription/{slug}"))
                down = 0
            except Blocked:
                raise
            except Exception as e:                            # site trouble: leave it alone for a minute
                log(f"{slug}: {type(e).__name__}")
                down += 1
                if down >= 5:
                    raise Blocked("site down")
                time.sleep(60)
                continue
            have[slug] = {**r, "listed": r["listed"].strftime("%Y-%m-%d"), **(s or {})}
            if i % 10 == 0:
                store.write_text(json.dumps(have))
                log(f"{i} of {len(todo)} read, now at {r['listed']:%b %Y}")
    except Blocked as e:
        note = f"the site asked to stop ({e}); using what was read so far"
    store.write_text(json.dumps(have))
    d = pd.DataFrame(have.values())
    d.attrs["note"] = note
    return d


def prepare(d: pd.DataFrame) -> pd.DataFrame:
    d = d.dropna(subset=["qib", "retail", "odds"]).copy()
    d["listed"] = pd.to_datetime(d["listed"])
    d["closed"] = pd.to_datetime(d["closed"], format="%d %b %Y")
    d["lot"] = d["lot"].fillna(14_800.0).clip(5_000, 15_500)
    d["gain"] = d["open"] / d["issue"] - 1
    today = pd.Timestamp.now().normalize()
    d = d[(d["listed"] < today) & (d["closed"] < d["listed"]) & d["gain"].between(-0.7, 3.0)].copy()
    d["win"] = d["lot"] * d["gain"] - FEE - PCT * d["lot"] * (1 + d["gain"])      # rupees if you are drawn
    d["worth"] = d["odds"] * d["win"]                                            # rupees per application
    return d.sort_values("closed").reset_index(drop=True)


def tval(x: pd.Series) -> float:
    return float(x.mean() / x.std() * math.sqrt(len(x))) if len(x) > 2 and x.std() > 0 else 0.0


def account(d: pd.DataFrame, slots: int = 1, tries: int = 5000, seed: int = 1) -> dict:
    """One application per slot at a time. Not drawn: money free 2 days after closing. Drawn: free after listing."""
    rng = np.random.default_rng(seed)
    total, applied, drawn = np.zeros(tries), np.zeros(tries), np.zeros(tries)
    free = np.full((tries, slots), np.datetime64("1990-01-01"))
    d = d.sort_values(["closed", "qib"], ascending=[True, False])          # same-day clash: the one funds want more
    for r in d.itertuples():
        k = free.argmin(axis=1)
        can = free[np.arange(tries), k] <= np.datetime64(r.closed)
        hit = can & (rng.random(tries) < r.odds)
        total += hit * r.win
        applied += can
        drawn += hit
        until = np.where(hit, np.datetime64(r.listed + timedelta(days=1)), np.datetime64(r.closed + timedelta(days=2)))
        idx = np.flatnonzero(can)
        free[idx, k[idx]] = until[idx]
    q = np.percentile(total, [10, 50, 90])
    return {"mean": total.mean(), "p10": q[0], "p50": q[1], "p90": q[2], "lose": float((total < 0).mean()),
            "none": float((drawn == 0).mean()), "applied": applied.mean(), "drawn": drawn.mean()}


def report(d: pd.DataFrame, note: str = "") -> str:
    L = [f"=== {VERSION} ===", __doc__.strip(), ""]
    if note:
        L.append("NOTE: " + note)
    raw = len(d)
    d = prepare(d)
    if len(d) < 60:
        return "\n".join(L + [f"only {len(d)} of {raw} IPOs readable: too few to judge"]) + "\n"
    yrs = sorted(d.listed.dt.year.unique())
    L.append(f"DATA: {len(d)} of {raw} main-board IPOs with full numbers, {d.listed.min():%b %Y} to {d.listed.max():%b %Y}; "
             f"real registrar odds for {d.odds_real.mean() * 100:.0f}%, else 1 / small-investor demand (which understates them)")
    L += ["", "BY YEAR (every IPO): count, opened up, average gain, average odds, average worth of one application"]
    for y in yrs:
        x = d[d.listed.dt.year == y]
        L.append(f"  {y}: {len(x):>4} {(x.gain > 0).mean() * 100:>5.0f}% {x.gain.mean() * 100:>+6.1f}% {x.odds.mean() * 100:>5.0f}% Rs {x.worth.mean():>+6.0f}")
    old, new = d[d.listed.dt.year <= 2025], d[d.listed.dt.year == 2026]
    L += ["", f"  {'rule':<10} | {'up to 2025':^38} | {'2026 (unseen)':^38}",
          f"  {'':<10} | {'IPOs':>5} {'Rs each':>8} {'t':>5} {'Rs/yr':>7} {'odds':>5} | {'IPOs':>5} {'Rs each':>8} {'t':>5} {'Rs/yr':>7} {'odds':>5}"]
    sc = {}
    for n, f in RULES.items():
        a, b = old[f(old)], new[f(new)]
        ny = max(1, old.listed.dt.year.nunique())
        sc[n] = (a.worth.mean() if len(a) >= 20 else -9e9, b)
        L.append(f"  {n:<10} | {len(a):>5} {a.worth.mean():>+8.0f} {tval(a.worth):>5.1f} {a.worth.sum() / ny:>+7.0f} {a.odds.mean() * 100:>4.0f}% "
                 f"| {len(b):>5} {b.worth.mean():>+8.0f} {tval(b.worth):>5.1f} {b.worth.sum():>+7.0f} {b.odds.mean() * 100:>4.0f}%")
    best = max(sc, key=lambda k: sc[k][0])
    b = sc[best][1]
    ok = len(b) >= 10 and b.worth.mean() > 0 and tval(b.worth) >= 2
    L += ["", f"  chosen on the years up to 2025: {best}  => 2026: {'PASS' if ok else 'fail'}"]
    for name, x in (("up to 2025", old[RULES[best](old)]), ("2026", b)):
        z = x.sort_values("worth")["worth"]
        cut = z.iloc[:-3]
        L.append(f"    {name}: without its 3 best IPOs Rs {cut.mean():+.0f} each (t {tval(cut):.1f}); the 3 best gave "
                 f"{z.iloc[-3:].sum() / max(z.sum(), 1e-9) * 100:.0f}% of the total; after 20% tax about Rs {z.mean() * 0.8:+.0f} each; "
                 f"middle IPO Rs {z.median():+.0f}; opened below the issue price {(x.gain < 0).mean() * 100:.0f}%")
    L += ["",
          "ACCOUNT TEST, Rs per year (lottery replayed 5,000 times)",
          f"  {'rule':<10} {'year':>5} {'money':>8} {'average':>8} {'bad luck':>9} {'middle':>7} {'good luck':>10} {'losing yr':>10} {'never drawn':>12} {'applied':>8} {'drawn':>6}"]
    for n in dict.fromkeys(["all", best]):
        for y in yrs:
            x = d[d.listed.dt.year == y]
            x = x[RULES[n](x)]
            for sl in (1, 2):
                if len(x):
                    r = account(x, sl)
                    L.append(f"  {n:<10} {y:>5} {sl * 15000:>8,} {r['mean']:>+8.0f} {r['p10']:>+9.0f} {r['p50']:>+7.0f} {r['p90']:>+10.0f} "
                             f"{r['lose'] * 100:>9.0f}% {r['none'] * 100:>11.0f}% {r['applied']:>8.1f} {r['drawn']:>6.1f}")
    x = new[RULES[best](new)].sort_values("worth", ascending=False)
    L += ["", f"2026 IPOs under '{best}', best and worst by worth of one application (big funds x, small investors x, odds, opened, Rs worth):"]
    for r in pd.concat([x.head(8), x.tail(5)]).drop_duplicates("slug").itertuples():
        L.append(f"  {r.slug[:38]:<38} {r.qib:>6.0f}x {r.retail:>6.1f}x {r.odds * 100:>4.0f}% {r.gain * 100:>+6.1f}% {r.worth:>+6.0f}")
    L += ["", f"DECISION IPO: {best if ok else 'nothing passed'}"]
    return "\n".join(L) + "\n"


def cmd_ipo_lab(cfg, args) -> None:
    d = collect(Path("data/ipo"), args.since, log=lambda s: print(s, flush=True))
    txt = report(d, d.attrs.get("note", ""))
    Path(args.out).write_text(txt)
    print(txt)
