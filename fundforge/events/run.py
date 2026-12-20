"""`python -m fundforge -c config/paper_3day.yaml event-study` (runs on the server: needs internet)."""
from __future__ import annotations

import json
import logging
import os
from datetime import date, datetime
from pathlib import Path

import pandas as pd

from ..data.prices import YFinanceProvider
from . import sources
from .study import BENCH, measure, report

log = logging.getLogger(__name__)


def _load_or_fetch(path: Path, fetch, refresh: bool) -> pd.DataFrame:
    if path.exists() and not refresh:
        return pd.read_csv(path, parse_dates=["ts"])
    rows = fetch()
    df = pd.DataFrame(rows)
    if len(df):
        df.to_csv(path, index=False)
    return df


def _market_caps(tickers: list[str], cache: Path) -> dict[str, float]:
    import yfinance as yf

    caps = json.loads(cache.read_text()) if cache.exists() else {}
    todo = [t for t in tickers if t not in caps]
    for k, t in enumerate(todo):
        try:
            caps[t] = float(yf.Ticker(t).fast_info["market_cap"] or 0) or None
        except Exception:
            caps[t] = None
        if k % 50 == 49:
            cache.write_text(json.dumps(caps))
    cache.write_text(json.dumps(caps))
    return caps


def cmd_event_study(cfg, args) -> None:
    data = Path(cfg.get("data.cache_dir", "data/cache")).parent
    data.mkdir(parents=True, exist_ok=True)
    end = date.fromisoformat(args.end) if args.end else date.today()
    start = date.fromisoformat(args.start)
    ua = os.environ.get("SEC_USER_AGENT", "FundForge Research sahilshakoor786@users.noreply.github.com")
    parts = []
    if "bse" in args.sources:
        orders = _load_or_fetch(data / "events_bse_orders_v3.csv",
                                lambda: sources.fetch_bse(start, end, sources.BSE_SUBCATS[:3]), args.refresh)
        recent = max(start, date(end.year - 1, end.month, 1))
        pr = _load_or_fetch(data / "events_bse_press_v3.csv",
                            lambda: sources.fetch_bse(recent, end, sources.BSE_SUBCATS[3:]), args.refresh)
        parts += [orders, pr]
    if "sec" in args.sources:
        parts.append(_load_or_fetch(data / "events_sec_v3.csv", lambda: sources.fetch_sec(start, end, ua), args.refresh))
    if "dod" in args.sources:
        parts.append(_load_or_fetch(data / "events_dod.csv",
                                    lambda: sources.fetch_dod(date(start.year - 2, 1, 1), end), args.refresh))
    parts = [p for p in parts if p is not None and len(p)]
    if not parts:
        print("No events fetched: data sources unreachable.")
        Path(args.out).write_text("=== event-study v3 ===\nNo events fetched: data sources unreachable.\n")
        return
    ev = pd.concat(parts, ignore_index=True)
    ev["ts"] = pd.to_datetime(ev["ts"], errors="coerce")
    ev = ev.dropna(subset=["ts", "ticker"])
    if "date_only" not in ev:
        ev["date_only"] = False
    ev["date_only"] = ev["date_only"].fillna(False).astype(bool)
    ev = ev.drop_duplicates(subset=["ticker", "ts", "kind"])
    print(f"events: {len(ev)}  by source: {ev.source.value_counts().to_dict()}")

    prov = YFinanceProvider(Path(cfg.get("data.cache_dir", "data/cache")) / "events", chunk=50, pause_s=1.0)
    tickers = sorted(ev.ticker.unique())
    p_start = (ev.ts.min() - pd.Timedelta(days=60)).date()
    prices = prov.history(tickers + list(BENCH.values()), p_start, end)
    bench = {m: prices.get(b) for m, b in BENCH.items()}
    print(f"prices for {len(prices)} of {len(tickers)} tickers")

    with_amt = sorted(ev.loc[ev.amount_local.notna(), "ticker"].unique())
    caps = _market_caps(with_amt, data / "market_caps.json")
    res = measure(ev, prices, bench)
    if len(res):
        def pct(r):
            cap = caps.get(r.ticker)
            if not cap or pd.isna(r.amount_local):
                return float("nan")
            cap_local = cap / 1e7 if r.market == "NSE" else cap / 1e6   # INR crore / USD million
            return 100 * r.amount_local / cap_local
        res["order_pct"] = res.apply(pct, axis=1)
        res.to_csv(data / "event_results.csv", index=False)
    meta = {"run": datetime.now().strftime("%Y-%m-%d %H:%M"), "start": ev.ts.min().date(), "end": ev.ts.max().date(),
            "n_events": len(ev)}
    txt = report(res, meta)
    Path(args.out).write_text(txt)
    print(txt)
