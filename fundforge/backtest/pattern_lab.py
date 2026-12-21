"""`pattern-lab`: test the stock-market patterns that published research says repeat.

Each pattern is a fixed rule (no fitting): on the last trading day of every month, rank the
stocks, hold the top N in equal weights for the next month, pay real costs on every change.
It is compared with simply holding the market index. Patterns tested (with the research):

  momentum_12_1      past 12-month return, skipping the last month (Jegadeesh & Titman 1993)
  momentum_nse       6m and 12m return divided by volatility (NSE's Nifty200 Momentum 30 method)
  near_52w_high      price close to its 52-week high (George & Hwang 2004)
  low_volatility     calmest stocks over the last year (low-volatility anomaly; strong in India)
  low_beta           stocks that move least with the market (betting against beta)
  low_max            no lottery-like jumps last month (Bali, Cakici & Whitelaw 2011: MAX effect)
  reversal_1m        last month's biggest losers bounce back (short-term reversal; strong in China/HK)
  same_month         stocks that did well in this calendar month in past years (Heston & Sadka 2008)
  momentum_lowvol    momentum_nse and low_volatility together (like Nifty Alpha Low-Vol 30)
  news_gap_drift     big gap up on heavy volume in the last month keeps drifting (earnings-drift proxy)
  (turn of the month is checked separately on the index: is the last day + first 3 days of a month
   better than the rest? It is a timing effect, so it can't be compared with holding the index.)

Rule: a pattern is switched on in a market only if, after costs,
  (1) it beat the index in BOTH halves of the period,
  (2) it beat simply holding ALL the same stocks equally ("same stocks") in BOTH halves, and
  (3) its deflated Sharpe above "same stocks" is at least 0.60, counting every pattern x market tried.
(v1 compared with the index only. The stock lists are today's members, so every pattern looked
great against the index just from picking today's survivors; v2 adds rule 2 to remove that.)
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import Config
from ..pipeline import Pipeline
from .metrics import deflated_sharpe, max_drawdown

VERSION = "pattern-lab v3"
UNIVERSE = {"NSE": "nse_200", "US": "us_500_history", "HK": "hk_hsi"}
# No free list of past NIFTY 200 / Hang Seng members exists, so there each month only the N most-traded
# stocks AT THAT TIME may be picked (a stock that was tiny then and big now can't be bought early).
TOP_BY_TURNOVER = {"NSE": 120, "HK": 50}
COST_PER_SIDE = {"NSE": 0.0022, "US": 0.0010, "HK": 0.0030}   # fees + taxes + slippage per buy or sell
PATTERNS = ["momentum_12_1", "momentum_nse", "near_52w_high", "low_volatility", "low_beta", "low_max",
            "reversal_1m", "same_month", "momentum_lowvol", "news_gap_drift"]


def _zs(df: pd.DataFrame) -> pd.DataFrame:
    return df.sub(df.mean(axis=1), axis=0).div(df.std(axis=1).replace(0, np.nan), axis=0)


def scores(panel: dict, bench: pd.Series, only: set[str] | None = None) -> dict[str, pd.DataFrame]:
    """Higher = more wanted. Every score on day d uses data up to day d only.
    `only`: compute just these patterns (the live bot needs one)."""
    if only:
        need = set(only)
        if "momentum_lowvol" in need:
            need |= {"momentum_nse", "low_volatility"}
        full = _scores(panel, bench, need)
        return {k: v for k, v in full.items() if k in only}
    return _scores(panel, bench, set(PATTERNS))


def _scores(panel: dict, bench: pd.Series, need: set[str]) -> dict[str, pd.DataFrame]:
    c, o, v = panel["close"], panel["open"], panel["volume"]
    r = c.pct_change(fill_method=None)
    vol252 = r.rolling(252, min_periods=200).std()
    out: dict[str, pd.DataFrame] = {}
    if "momentum_12_1" in need:
        out["momentum_12_1"] = c.shift(21) / c.shift(252) - 1
    m6, m12 = c / c.shift(126) - 1, c / c.shift(252) - 1
    if "momentum_nse" in need:
        out["momentum_nse"] = (_zs(m6 / vol252) + _zs(m12 / vol252)) / 2
    if "near_52w_high" in need:
        out["near_52w_high"] = c / c.rolling(252, min_periods=200).max()
    if "low_volatility" in need:
        out["low_volatility"] = -vol252
    if "low_beta" in need:
        br = bench.pct_change(fill_method=None)
        cov = r.rolling(252, min_periods=200).cov(br)
        out["low_beta"] = -(cov.div(br.rolling(252, min_periods=200).var(), axis=0))
    if "low_max" in need:
        out["low_max"] = -r.rolling(21, min_periods=15).apply(lambda x: np.sort(x)[-5:].mean(), raw=True)
    if "reversal_1m" in need:
        out["reversal_1m"] = -(c / c.shift(21) - 1)
    if "same_month" in need:
        # same calendar month in past years, ranked on each month's last TRADING day
        me = c.index[_month_ends(c.index)]
        mret = c.loc[me].pct_change(fill_method=None)
        same = pd.DataFrame(np.nan, index=me, columns=c.columns)
        for i, d in enumerate(me):
            nxt = d.month % 12 + 1                              # the month we are about to hold
            past = mret.iloc[:i + 1]
            past = past[past.index.month == nxt]
            if len(past):
                same.iloc[i] = past.mean().values
        out["same_month"] = same.reindex(c.index).ffill()
    if "momentum_lowvol" in need:
        out["momentum_lowvol"] = (_zs(out["momentum_nse"]) + _zs(out["low_volatility"])) / 2
    if "news_gap_drift" in need:
        gap = o / c.shift(1) - 1
        vratio = v / v.rolling(60, min_periods=40).median()
        event = (gap.where((gap > 0.04) & (vratio > 3)))
        out["news_gap_drift"] = event.rolling(21, min_periods=1).max()
    return out


def _month_ends(idx: pd.DatetimeIndex) -> list[int]:
    s = pd.Series(np.arange(len(idx)), index=idx)
    return list(s.groupby([idx.year, idx.month]).last().values)


def run_pattern(name: str, panel: dict, bench: pd.Series, sc: dict, eligible: pd.DataFrame,
                cost: float, top_n: int = 10, start_i: int = 260) -> pd.Series:
    """Daily portfolio returns (after costs). Ranked at a month-end close, traded at the NEXT close."""
    c = panel["close"]
    r = c.pct_change(fill_method=None).fillna(0.0)
    idx = c.index
    w = pd.DataFrame(0.0, index=idx, columns=c.columns)
    cost_s = pd.Series(0.0, index=idx)
    ends = [i for i in _month_ends(idx) if i >= start_i and i + 2 < len(idx)]
    prev = pd.Series(0.0, index=c.columns)
    if name == "turn_of_month":
        ew = eligible.astype(float)
        for i in ends:
            on = idx[i:i + 4]                                    # last day of month .. 3rd day of next
            names = ew.iloc[i][ew.iloc[i] > 0].index
            tgt = pd.Series(0.0, index=c.columns)
            if len(names):
                tgt[names] = 1.0 / len(names)
            # held from the close of the last day (traded there) for the next 3 returns
            for d in on[1:]:
                w.loc[d] = tgt
            cost_s.iloc[i] += cost * 2                           # in and out every month
        port = (w * r).sum(axis=1) - cost_s
        return port.iloc[start_i:]
    s = sc[name]
    for k, i in enumerate(ends):
        row = s.iloc[i].where(eligible.iloc[i]).dropna()
        tgt = pd.Series(0.0, index=c.columns)
        if len(row):              # fewer qualifying stocks than slots (event patterns): the rest stays in cash
            tgt[row.nlargest(min(top_n, len(row))).index] = 1.0 / top_n
        j_from = i + 2                                           # trade at the next close: first return day after that
        j_to = ends[k + 1] + 2 if k + 1 < len(ends) else len(idx)
        w.iloc[j_from:j_to] = tgt.values
        cost_s.iloc[i + 1] += cost * float((tgt - prev).abs().sum())
        prev = tgt
    port = (w * r).sum(axis=1) - cost_s
    return port.iloc[start_i:]


def evaluate2(port: pd.Series, bench_r: pd.Series, ew_r: pd.Series, n_trials: int) -> dict:
    """Against the index AND against holding all the same stocks equally."""
    a = evaluate(port, bench_r, n_trials)
    b = evaluate(port, ew_r, n_trials)
    a.update({"ew_cagr": b["index_cagr"], "vs_ew": b["excess"], "ew_half1": b["half1"], "ew_half2": b["half2"],
              "dsr_vs_ew": b["dsr_excess"], "t_vs_ew": b["t_excess"]})
    return a


def evaluate(port: pd.Series, bench_r: pd.Series, n_trials: int) -> dict:
    port = port.dropna()
    b = bench_r.reindex(port.index).fillna(0.0)
    eq, beq = (1 + port).cumprod(), (1 + b).cumprod()
    yrs = len(port) / 252
    cagr = eq.iloc[-1] ** (1 / yrs) - 1
    bcagr = beq.iloc[-1] ** (1 / yrs) - 1
    half = len(port) // 2
    ex_halves = []
    for a, z in ((0, half), (half, len(port))):
        pe, be = (1 + port.iloc[a:z]).prod(), (1 + b.iloc[a:z]).prod()
        y = (z - a) / 252
        ex_halves.append(pe ** (1 / y) - be ** (1 / y))
    ex = port - b
    dsr = deflated_sharpe(ex, n_trials)["dsr"]
    t = ex.mean() / (ex.std(ddof=1) / math.sqrt(len(ex))) if ex.std() > 0 else 0.0
    sharpe = port.mean() / port.std() * math.sqrt(252) if port.std() > 0 else 0.0
    return {"cagr": cagr, "index_cagr": bcagr, "excess": cagr - bcagr, "half1": ex_halves[0], "half2": ex_halves[1],
            "dsr_excess": dsr, "t_excess": t, "sharpe": sharpe, "maxdd": max_drawdown(eq), "years": yrs}


def passes(row: dict) -> bool:
    if "ew_half1" in row:
        return (row["half1"] > 0 and row["half2"] > 0 and row["ew_half1"] > 0 and row["ew_half2"] > 0
                and (row["dsr_vs_ew"] or 0) >= 0.60)
    return row["half1"] > 0 and row["half2"] > 0 and (row["dsr_excess"] or 0) >= 0.60


def market_data(cfg: Config, m: str, years: int = 11) -> tuple[dict, pd.Series, pd.DataFrame]:
    """Prices for a market plus a fair 'could be bought then' mask (see UNIVERSE / TOP_BY_TURNOVER)."""
    c2 = Config(dict(cfg.data), cfg.path)
    if UNIVERSE[m] == "us_500_history":
        from ..data.universe import sp500_ever
        c2.set(f"markets.{m}.universe", sp500_ever("2015-06-01"))
    else:
        c2.set(f"markets.{m}.universe", UNIVERSE[m])
    c2.set("data.history_years", years)
    _, panel, bench, _ = Pipeline(c2).load_prices(m)
    for k in ("open", "high", "low", "close"):
        panel[k] = panel[k].ffill(limit=3)
    panel["volume"] = panel["volume"].fillna(0)
    mc = c2.market(m)
    turnover = (panel["close"] * panel["volume"]).rolling(20, min_periods=15).mean()
    elig = (turnover >= float(mc.get("min_avg_turnover", 0))) & (panel["close"] >= float(mc.get("min_price", 0)))
    if UNIVERSE[m] == "us_500_history":
        from ..data.universe import sp500_member_mask
        elig &= sp500_member_mask(panel["close"].index, panel["close"].columns)
    if m in TOP_BY_TURNOVER:
        elig &= turnover.rank(axis=1, ascending=False) <= TOP_BY_TURNOVER[m]
    return panel, bench, elig


def cmd_pattern_lab(cfg: Config, args) -> None:
    markets = [m for m in ("NSE", "US", "HK") if cfg.get(f"markets.{m}.enabled")]
    n_trials = len(PATTERNS) * len(markets)
    rows = []
    L = [f"=== {VERSION} ===",
         "Each pattern is a fixed rule from published research: rank stocks at each month-end, hold the top 10",
         "equally for a month, pay real costs. ~10 years of real prices.",
         "Switched on only if, after costs, it beat (1) the index and (2) holding all the same stocks equally",
         f"('same stk') in BOTH halves, and (3) deflated Sharpe vs 'same stk' >= 0.60 ({n_trials} tries counted).",
         "US: real past S&P 500 members on each date (incl. ones that later left). NSE/HK: today's list, but each",
         "month only the most-traded stocks at that time can be picked (no free list of past members).", ""]
    for m in markets:
        panel, bench, elig = market_data(cfg, m, int(getattr(args, "years", 11)))
        sc = scores(panel, bench)
        bench_r = bench.pct_change(fill_method=None).fillna(0.0)
        dr = panel["close"].pct_change(fill_method=None)
        ew_r = dr.where(elig.shift(1).fillna(False).astype(bool)).mean(axis=1).fillna(0.0)
        L.append(f"{m}: {panel['close'].shape[1]} stocks, {panel['close'].index[0].date()} to {panel['close'].index[-1].date()}"
                 f" (test starts after a 1-year warm-up)")
        L.append(f"{'pattern':<16} {'yearly':>7} {'index':>7} {'same stk':>8} {'vs index':>9} {'vs same':>8} "
                 f"{'halves vs same':>15} {'deflated':>8} {'worst fall':>10}  verdict")
        for p in PATTERNS:
            try:
                port = run_pattern(p, panel, bench, sc, elig, COST_PER_SIDE[m])
                ev = evaluate2(port, bench_r, ew_r, n_trials)
            except Exception as e:
                L.append(f"{p:<16} failed: {e}")
                continue
            ev.update({"market": m, "pattern": p, "pass": passes(ev)})
            rows.append(ev)
            L.append(f"{p:<16} {ev['cagr'] * 100:>6.1f}% {ev['index_cagr'] * 100:>6.1f}% {ev['ew_cagr'] * 100:>7.1f}% "
                     f"{ev['excess'] * 100:>+8.1f}% {ev['vs_ew'] * 100:>+7.1f}% "
                     f"{ev['ew_half1'] * 100:>+7.1f}%/{ev['ew_half2'] * 100:>+5.1f}% {ev['dsr_vs_ew']:>8.2f} "
                     f"{ev['maxdd'] * 100:>9.1f}%  {'PASS' if ev['pass'] else '-'}")
            print(L[-1], flush=True)
        # turn of the month on the index itself
        idx = bench_r.index
        tom = pd.Series(False, index=idx)
        for i in _month_ends(idx):
            tom.iloc[i:i + 4] = True
        a, b2 = bench_r[tom].iloc[1:], bench_r[~tom].iloc[1:]
        tt = (a.mean() - b2.mean()) / math.sqrt(a.var() / len(a) + b2.var() / len(b2))
        L.append(f"turn of the month ({m} index): {a.mean() * 100:+.3f}% a day on the last+first 3 days vs "
                 f"{b2.mean() * 100:+.3f}% on other days (t {tt:.1f}){' - real' if tt >= 2 else ' - not reliable'}")
        L.append("")
    L.append("PASSED (switch on): " + (", ".join(f"{r['market']} {r['pattern']}" for r in rows if r["pass"]) or "none"))
    txt = "\n".join(L) + "\n"
    Path(args.out).write_text(txt)
    pd.DataFrame(rows).to_csv(Path(args.out).with_suffix(".csv"), index=False)
    print(txt)
