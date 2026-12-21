"""`pattern-miner`: search for NEW stock patterns ourselves, without fooling ourselves.

How it stays honest:
  1. ~25 simple measures of each stock at every month-end (past returns over many lengths, calm vs
     jumpy, volume changes, overnight vs daytime moves, gaps, size, smoothness of the rise, ...).
  2. ~1,200 candidate rules: every measure alone (high or low) and every pair of measures combined.
  3. Each rule buys its top 10 stocks for a month, pays real costs, and is compared with holding ALL
     the stocks that could be bought that month equally ('same stocks').
  4. SEARCH only on 2016-2021. Keep the best few: the 5 that worked best across all three markets
     together, plus the 3 best in each market alone.
  5. Test ONLY those on 2022-2026, which the search never saw. That test is the result.
  6. Rule set before the results: a rule is switched on (as a side test) in a market only if on
     2022-2026 it beat 'same stocks' after costs with t >= 2.0 and its deflated Sharpe, counting
     every rule tested on 2022-2026, is at least 0.80. (On made-up random prices a rule reached 0.60,
     so 0.60 is too easy for a search.)
"""
from __future__ import annotations

import itertools
import math
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import Config
from .metrics import deflated_sharpe
from .pattern_lab import COST_PER_SIDE, _month_ends, market_data

VERSION = "pattern-miner v1"
SPLIT = pd.Timestamp("2021-12-31")      # search on month-ends up to here; test after
TOP_N = 10
N_ACROSS, N_EACH = 5, 3

PLAIN = {
    "r5": "last week's return", "r21": "last month's return", "r63": "3-month return",
    "r126": "6-month return", "r252": "12-month return", "r12_1": "12-month return skipping last month",
    "vol21": "1-month jumpiness", "vol63": "3-month jumpiness", "vol252": "1-year jumpiness",
    "hi52": "closeness to 1-year high", "lo52": "height above 1-year low",
    "vratio": "volume now vs last 6 months", "size": "how much it trades (size)",
    "maxret21": "biggest one-day jump last month", "skew63": "lopsided moves (3 months)",
    "beta": "moves with the market", "overnight21": "overnight gains last month",
    "intraday21": "daytime gains last month", "updays63": "share of up days (3 months)",
    "smooth252": "smoothness of the 1-year rise", "amihud21": "price impact of trading (illiquid)",
    "gaps63": "number of big opening gaps", "range21": "daily high-low range",
    "consist12": "share of up months in last year", "accel": "last 3 months faster than the 9 before",
}


def month_features(panel: dict, bench: pd.Series, include_last: bool = False
                   ) -> tuple[pd.DatetimeIndex, dict, pd.DataFrame]:
    """Features at each month-end (data up to that day only) and the next month's return, bought at
    the NEXT day's close and sold at the close the day after the next month-end.
    include_last: also the latest day (for the live side test; its next-month return is unknown)."""
    c, o, h, lo, v = (panel[k] for k in ("close", "open", "high", "low", "volume"))
    idx = c.index
    pos = [p for p in _month_ends(idx) if include_last or p + 1 < len(idx)]
    me = idx[pos]
    take = lambda df: df.iloc[pos].astype("float32").set_axis(me)
    r = c.pct_change(fill_method=None)
    f: dict[str, pd.DataFrame] = {}
    for k, n in (("r5", 5), ("r21", 21), ("r63", 63), ("r126", 126), ("r252", 252)):
        f[k] = take(c / c.shift(n) - 1)
    f["r12_1"] = take(c.shift(21) / c.shift(252) - 1)
    f["accel"] = take((c / c.shift(63)) ** 3 - c.shift(63) / c.shift(252))
    for k, n, mp in (("vol21", 21, 15), ("vol63", 63, 45), ("vol252", 252, 200)):
        f[k] = take(r.rolling(n, min_periods=mp).std())
    f["hi52"] = take(c / c.rolling(252, min_periods=200).max())
    f["lo52"] = take(c / c.rolling(252, min_periods=200).min())
    f["vratio"] = take(v.rolling(21, min_periods=15).mean() / v.rolling(126, min_periods=90).mean())
    dv = c * v
    f["size"] = take(np.log1p(dv.rolling(60, min_periods=40).mean()))
    f["maxret21"] = take(r.rolling(21, min_periods=15).max())
    f["skew63"] = take(r.rolling(63, min_periods=45).skew())
    br = bench.pct_change(fill_method=None)
    f["beta"] = take(r.rolling(252, min_periods=200).cov(br).div(br.rolling(252, min_periods=200).var(), axis=0))
    on = np.log(o / c.shift(1))
    f["overnight21"] = take(on.rolling(21, min_periods=15).sum())
    f["intraday21"] = take(np.log(c / o).rolling(21, min_periods=15).sum())
    up = (r > 0).astype("float32").where(r.notna())
    dn = (r < 0).astype("float32").where(r.notna())
    f["updays63"] = take(up.rolling(63, min_periods=45).mean())
    f["smooth252"] = take(np.sign(c / c.shift(252) - 1) * (up.rolling(252, min_periods=200).mean()
                                                            - dn.rolling(252, min_periods=200).mean()))
    f["amihud21"] = take((r.abs() / dv.replace(0, np.nan)).rolling(21, min_periods=15).mean())
    f["gaps63"] = take(((o / c.shift(1) - 1).abs() > 0.03).astype("float32").where(on.notna())
                       .rolling(63, min_periods=45).sum())
    f["range21"] = take(((h - lo) / c).rolling(21, min_periods=15).mean())
    mret = c.iloc[pos].pct_change(fill_method=None)
    f["consist12"] = (mret > 0).astype("float32").where(mret.notna()).rolling(12, min_periods=10).mean() \
        .astype("float32").set_axis(me)
    buy = c.iloc[[min(p + 1, len(idx) - 1) for p in pos]].to_numpy()
    fwd = np.full(buy.shape, np.nan)
    fwd[:-1] = buy[1:] / buy[:-1] - 1
    if include_last and pos and pos[-1] + 1 >= len(idx):
        fwd[-1] = np.nan
        if len(pos) > 1 and pos[-2] + 1 >= len(idx) - 1:
            fwd[-2] = np.nan
    return me, f, pd.DataFrame(fwd, index=me, columns=c.columns)


def candidates(names: list[str]) -> list[tuple[tuple[str, int], ...]]:
    out = [((n, s),) for n in names for s in (1, -1)]
    for a, b in itertools.combinations(names, 2):
        for sa, sb in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            out.append(((a, sa), (b, sb)))
    return out


def label(cand) -> str:
    return " + ".join(("high " if s > 0 else "low ") + PLAIN.get(n, n) for n, s in cand)


def key(cand) -> str:
    return "+".join(f"{'' if s > 0 else '-'}{n}" for n, s in cand)


class MarketBook:
    """Everything one market needs to score a rule fast (numpy, month-ends x stocks)."""

    def __init__(self, me, feats, fwd, avail, cost):
        self.me = me
        self.avail = avail.to_numpy() & np.isfinite(fwd.to_numpy())
        self.fwd = np.where(self.avail, fwd.to_numpy(), np.nan)
        self.cost = cost
        self.ranks = {}
        for k, df in feats.items():
            x = df.where(avail).rank(axis=1, pct=True).to_numpy(dtype="float32")
            self.ranks[k] = x
        self.base = np.nanmean(self.fwd, axis=1)

    def run(self, cand) -> np.ndarray:
        """Monthly return above 'same stocks', after costs (NaN where there was nothing to buy)."""
        s = sum(sgn * self.ranks[n] for n, sgn in cand)
        s = np.where(self.avail & np.isfinite(s), s, -np.inf)
        T = s.shape[0]
        picks = np.argpartition(-s, TOP_N - 1, axis=1)[:, :TOP_N]
        ok = np.take_along_axis(s, picks, axis=1) > -np.inf
        ret = np.where(ok, np.take_along_axis(self.fwd, picks, axis=1), np.nan)
        port = np.nanmean(np.where(ok.any(axis=1, keepdims=True), ret, np.nan), axis=1)
        ex = port - self.base
        held = [set(p[o]) for p, o in zip(picks, ok)]
        churn = np.array([1.0] + [1 - len(held[i] & held[i - 1]) / TOP_N for i in range(1, T)])
        ex = ex - churn * 2 * self.cost
        ex[ok.sum(axis=1) < TOP_N] = np.nan          # not enough stocks yet (warm-up months)
        return ex


def stats(ex: np.ndarray) -> dict:
    x = ex[np.isfinite(ex)]
    if len(x) < 12 or x.std() == 0:
        return {"n": len(x), "yearly": float("nan"), "t": float("nan"), "dsr": float("nan")}
    yearly = (1 + x.mean()) ** 12 - 1
    return {"n": len(x), "yearly": yearly, "t": x.mean() / (x.std(ddof=1) / math.sqrt(len(x)))}


def cmd_pattern_miner(cfg: Config, args) -> None:
    markets = [m for m in ("NSE", "US", "HK") if cfg.get(f"markets.{m}.enabled")]
    books: dict[str, MarketBook] = {}
    for m in markets:
        panel, bench, elig = market_data(cfg, m, int(getattr(args, "years", 11)))
        me, feats, fwd = month_features(panel, bench)
        avail = elig.reindex(me).fillna(False).astype(bool)
        books[m] = MarketBook(me, feats, fwd, avail, COST_PER_SIDE[m])
        del panel, feats
        print(f"{m}: {fwd.shape[1]} stocks, {len(me)} month-ends", flush=True)
    names = list(PLAIN)
    cands = candidates(names)
    search: dict[str, dict[str, dict]] = {m: {} for m in markets}
    for i, cnd in enumerate(cands):
        for m in markets:
            ex = books[m].run(cnd)
            search[m][key(cnd)] = stats(ex[books[m].me <= SPLIT])
        if i % 200 == 0:
            print(f"searched {i}/{len(cands)} rules", flush=True)
    by_key = {key(c): c for c in cands}
    # pick, by a rule fixed in advance: best across markets (mean t), then best in each market
    across = sorted(by_key, key=lambda k: -np.nanmean([search[m][k]["t"] for m in markets]))[:N_ACROSS]
    tests = [(m, k, "across markets") for k in across for m in markets]
    for m in markets:
        best = [k for k in sorted(by_key, key=lambda k: -np.nan_to_num(search[m][k]["t"], nan=-9))
                if k not in across][:N_EACH]
        tests += [(m, k, f"best in {m}") for k in best]
    n_tests = len(tests)
    rows = []
    for m, k, why in tests:
        ex = books[m].run(by_key[k])
        hold = ex[books[m].me > SPLIT]
        h = stats(hold)
        h["dsr"] = deflated_sharpe(pd.Series(hold[np.isfinite(hold)]), n_tests)["dsr"]
        s = search[m][k]
        rows.append({"market": m, "rule": k, "plain": label(by_key[k]), "chosen": why,
                     "search_yearly": s["yearly"], "search_t": s["t"], "test_yearly": h["yearly"],
                     "test_t": h["t"], "test_dsr": h["dsr"], "test_months": h["n"],
                     "passed": bool(h["yearly"] > 0 and h["t"] >= 2.0 and (h["dsr"] or 0) >= 0.80)})
    df = pd.DataFrame(rows)
    L = [f"=== {VERSION} ===",
         f"Searched {len(cands)} rules x {len(markets)} markets on month-ends up to {SPLIT.date()} (search period).",
         f"Then tested only the {n_tests} picks on {SPLIT.date()} onward (test period, never seen by the search).",
         "Each rule: top 10 stocks for a month, real costs, compared with holding all buyable stocks equally.",
         "'yearly' = how much a year it beat holding all the same stocks. Pass = beat them in the test period",
         f"with t >= 2.0 AND deflated Sharpe >= 0.80 counting all {n_tests} tests. US uses real past S&P 500 members.",
         "NSE/HK: today's lists, but only the then-most-traded stocks could be picked each month.", ""]
    for m in markets:
        L.append(f"{m}  {'rule':<84} {'search':>7} {'t':>5}   {'TEST':>7} {'t':>5} {'defl':>5}  verdict")
        for r in df[df.market == m].itertuples():
            L.append(f"   {r.plain[:84]:<84} {r.search_yearly * 100:>+6.1f}% {r.search_t:>5.1f}   "
                     f"{r.test_yearly * 100:>+6.1f}% {r.test_t:>5.1f} {r.test_dsr:>5.2f}  {'PASS' if r.passed else '-'}")
        L.append("")
    srch = df["search_yearly"].mean() * 100
    test = df["test_yearly"].mean() * 100
    L.append(f"Average of the picks: {srch:+.1f}% a year in the search period -> {test:+.1f}% a year in the test period.")
    passed = df[df["passed"]]
    L.append("PASSED (switch on as side test): " + (", ".join(f"{r.market} {r.rule}" for r in passed.itertuples())
                                                    or "none"))
    txt = "\n".join(L) + "\n"
    Path(args.out).write_text(txt)
    df.to_csv(Path(args.out).with_suffix(".csv"), index=False)
    pd.DataFrame([{"market": m, "rule": k, **v} for m in markets for k, v in search[m].items()]) \
        .to_csv(Path(args.out).with_name("pattern_miner_search.csv"), index=False)
    print(txt)


def parse_rule(rule: str) -> tuple[tuple[str, int], ...]:
    """'vol252+consist12' or '-size+vol252' -> ((name, sign), ...)."""
    out = []
    for part in rule.split("+"):
        sign = -1 if part.startswith("-") else 1
        name = part.lstrip("-")
        if name not in PLAIN:
            raise KeyError(f"unknown measure {name}")
        out.append((name, sign))
    return tuple(out)


def rule_scores_now(panel: dict, bench: pd.Series, rule: str, eligible: pd.Series) -> pd.Series:
    """Today's score of a mined rule for each buyable stock (higher = picked first)."""
    cand = parse_rule(rule)
    me, feats, _ = month_features(panel, bench, include_last=True)
    total = None
    for name, sign in cand:
        x = feats[name].iloc[-1].where(eligible.reindex(feats[name].columns).fillna(False).astype(bool))
        part = sign * x.rank(pct=True)
        total = part if total is None else total + part
    return total.dropna()
