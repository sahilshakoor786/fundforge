"""Event study: after a news event, did the stock really beat the market?

For every event we find the first price we could actually have traded at
(the next market open after the announcement), then measure the stock's
return minus the index return over 1, 3 and 5 trading days, after costs.
We also measure the jump that happened BEFORE we could trade (already priced in)
and flag Indian stocks that opened locked at the upper circuit (no sellers: a
real order would not have filled).
"""
from __future__ import annotations

import logging
import math
from datetime import time as dtime

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

OPEN_T = {"NSE": dtime(9, 15), "US": dtime(9, 30), "HK": dtime(9, 30)}
CLOSE_T = {"NSE": dtime(15, 30), "US": dtime(16, 0), "HK": dtime(16, 0)}
COST_ROUND_TRIP = {"NSE": 0.0035, "US": 0.0010}   # STT+brokerage+slippage / spread+slippage
BENCH = {"NSE": "^NSEI", "US": "SPY"}
VERSION = "event-study v3"


def entry_index(dates: pd.DatetimeIndex, ts: pd.Timestamp, market: str, date_only: bool) -> int | None:
    """Position of the first daily bar whose OPEN is after the announcement."""
    d = ts.normalize()
    if date_only:                 # time unknown: assume we only see it after that day's close
        pos = dates.searchsorted(d, side="right")
    elif ts.time() < OPEN_T[market]:
        pos = dates.searchsorted(d, side="left")
    else:
        pos = dates.searchsorted(d, side="right")
    return int(pos) if pos < len(dates) else None


def measure(events: pd.DataFrame, prices: dict[str, pd.DataFrame], bench: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for ev in events.itertuples(index=False):
        px = prices.get(ev.ticker)
        bx = bench.get(ev.market)
        if px is None or bx is None or len(px) < 30:
            continue
        i = entry_index(px.index, ev.ts, ev.market, bool(getattr(ev, "date_only", False)))
        if i is None or i < 21 or i + 5 >= len(px):
            continue
        o, c, h = px["open"].values, px["close"].values, px["high"].values
        if not (o[i] > 0 and c[i - 1] > 0):
            continue
        d_entry = px.index[i]
        b = bx.reindex(px.index).ffill()
        bo, bc = b["open"].values, b["close"].values
        gap = o[i] / c[i - 1] - 1
        bgap = bo[i] / bc[i - 1] - 1 if bc[i - 1] > 0 else 0.0
        rec = {"ticker": ev.ticker, "market": ev.market, "source": ev.source, "kind": ev.kind,
               "direction": ev.direction, "ts": ev.ts, "entry": d_entry, "headline": ev.headline,
               "amount_local": ev.amount_local, "gap_before": gap - bgap}
        for n in (1, 3, 5):
            j = i + n - 1
            r = c[j] / o[i] - 1
            br = bc[j] / bo[i] - 1 if bo[i] > 0 else 0.0
            rec[f"ar{n}"] = (r - br) * ev.direction - COST_ROUND_TRIP[ev.market]
        # liquidity: average traded value over the 20 days before entry
        tv = (px["close"].values[i - 20:i] * px["volume"].values[i - 20:i])
        rec["adv"] = float(np.nanmean(tv)) if len(tv) else np.nan
        rec["mcap_proxy"] = np.nan
        # upper circuit at the open (India): opened at the day's high, up 4.9%+, closed there
        rec["locked"] = bool(ev.market == "NSE" and gap > 0.049 and abs(o[i] - h[i]) < 1e-9 and abs(c[i] - h[i]) < 1e-9)
        rows.append(rec)
    return pd.DataFrame(rows)


def _stats(x: pd.Series) -> dict:
    x = x.dropna()
    n = len(x)
    if n == 0:
        return {"n": 0}
    m, sd = x.mean(), x.std(ddof=1) if n > 1 else float("nan")
    t = m / (sd / math.sqrt(n)) if n > 1 and sd > 0 else float("nan")
    return {"n": n, "mean": m, "median": x.median(), "t": t, "hit": (x > 0).mean()}


def table(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    out = []
    for key, g in df.groupby(by, dropna=False):
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(by, key))
        row["n"] = len(g)
        row["gap_before"] = g["gap_before"].mean()
        for n in (1, 3, 5):
            s = _stats(g[f"ar{n}"])
            row[f"ar{n}"] = s.get("mean", np.nan)
            row[f"t{n}"] = s.get("t", np.nan)
            row[f"hit{n}"] = s.get("hit", np.nan)
        out.append(row)
    return pd.DataFrame(out).sort_values("n", ascending=False)


def fmt_table(t: pd.DataFrame) -> str:
    if t.empty:
        return "  (no events)\n"
    t = t.copy()
    for c in ("gap_before", "ar1", "ar3", "ar5", "hit1", "hit3", "hit5"):
        if c in t:
            t[c] = (t[c] * 100).map(lambda v: f"{v:+.2f}%" if c.startswith(("gap", "ar")) and pd.notna(v)
                                    else (f"{v:.0f}%" if pd.notna(v) else ""))
    for c in ("t1", "t3", "t5"):
        if c in t:
            t[c] = t[c].map(lambda v: f"{v:+.1f}" if pd.notna(v) else "")
    return t.to_string(index=False) + "\n"


def report(res: pd.DataFrame, meta: dict) -> str:
    L = [f"=== {VERSION} ===", f"run: {meta.get('run')}", f"period: {meta.get('start')} to {meta.get('end')}",
         f"events found: {meta.get('n_events')}  measured (had prices): {len(res)}",
         "How to read: gap_before = jump between the last close before the news and the first open we",
         "could trade at (already priced in, we cannot earn it). ar1/ar3/ar5 = stock return minus the index",
         "from that open to the close 1, 3 and 5 trading days later, AFTER trading costs, in the direction",
         "the news points (bad news = a short we do not take, shown only to judge the signal).",
         "t = t-statistic (above +2 = unlikely to be luck). hit = share of events that made money.",
         "locked = Indian stock opened stuck at its upper limit, so a buy order would not have filled.", ""]
    if res.empty:
        L.append("No measurable events (data sources may have been unreachable).")
        return "\n".join(L)
    fill = res[~res["locked"]]
    L.append(f"--- By source and event type (excluding {int(res['locked'].sum())} locked-at-limit opens) ---")
    L.append(fmt_table(table(fill, ["source", "kind"])))
    nse = fill[fill.market == "NSE"].copy()
    if len(nse):
        nse["liquidity"] = pd.cut(nse["adv"] / 1e7, [-1, 1, 10, 100, 1e12],
                                  labels=["<1 cr/day (micro)", "1-10 cr/day (small)", "10-100 cr/day (mid)", ">100 cr/day (large)"])
        L.append("--- India orders/contracts by company size (average daily traded value) ---")
        L.append(fmt_table(table(nse[nse.kind.isin(["order_win", "gov_contract"])], ["liquidity"])))
        if "order_pct" in nse:
            o = nse[nse.order_pct.notna()].copy()
            if len(o):
                o["order_size"] = pd.cut(o["order_pct"], [-1, 1, 5, 15, 1e9],
                                         labels=["<1% of company value", "1-5%", "5-15%", ">15%"])
                L.append("--- India orders by order value vs company market value ---")
                L.append(fmt_table(table(o, ["order_size"])))
    dod = fill[fill.source == "DoD"].copy()
    if len(dod) and "order_pct" in dod:
        d = dod[dod.order_pct.notna()].copy()
        if len(d):
            d["contract_size"] = pd.cut(d["order_pct"], [-1, 0.25, 1, 3, 1e9],
                                        labels=["<0.25% of company value", "0.25-1%", "1-3%", ">3%"])
            L.append("--- US Defense Department contracts by size vs company market value ---")
            L.append(fmt_table(table(d, ["contract_size"])))
    us = fill[fill.market == "US"].copy()
    if len(us):
        us["liquidity"] = pd.cut(us["adv"] / 1e6, [-1, 5, 50, 500, 1e12],
                                 labels=["<$5M/day (micro)", "$5-50M/day (small)", "$50-500M/day (mid)", ">$500M/day (large)"])
        L.append("--- US events by company size (average daily traded value) ---")
        L.append(fmt_table(table(us, ["liquidity"])))
    L.append("--- Biggest 1-day winners and losers after entry (sanity check) ---")
    cols = ["entry", "ticker", "kind", "gap_before", "ar1", "headline"]
    top = pd.concat([fill.nlargest(5, "ar1"), fill.nsmallest(5, "ar1")])[cols].copy()
    top["gap_before"] = (top["gap_before"] * 100).round(1)
    top["ar1"] = (top["ar1"] * 100).round(1)
    top["headline"] = top["headline"].str.slice(0, 70)
    L.append(top.to_string(index=False))
    return "\n".join(L) + "\n"
