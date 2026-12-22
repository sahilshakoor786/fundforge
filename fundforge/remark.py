"""`remark`: correct the saved daily numbers with real closing prices, then redo the latest close."""
from __future__ import annotations

from pathlib import Path

from .config import Config
from .engine import Engine


def cmd_remark(cfg: Config, args) -> None:
    e = Engine(cfg)
    L = [f"=== {args.id} ===", "Daily numbers re-valued at the real closing prices (orders x official closes)."]
    for m, mk in e.markets.items():
        try:
            state = e._state(m)
            want = mk.last_completed_session()
            now = mk.now()
            in_session = mk.is_trading_day(now.date()) and mk.open <= now.time() < mk.close
            L.append(f"{m}: latest finished session {want}, prices up to {state.dates[-1].date()}")
            for c in e.fix_ledger(m, state):
                was = "missing" if c["was"] is None else f"{c['was']:,.2f}"
                L.append(f"   {c['day']}: {was} -> {c['now']:,.2f}")
            if not in_session and state.dates[-1].date() == want:
                out = e.job_daily(m)
                if out.get("summary"):
                    s = out["summary"]
                    L.append(f"   close {s['day']}: equity {s['equity']:,.2f}, day {s['day_pnl']:+,.2f}, "
                             f"since start {s['total_pnl']:+,.2f}, index day {s.get('bench_day_pct')}")
                    e.store.kv_set(f"last_daily:{m}", want.isoformat())
            for r in e.store.equity_curve(m).itertuples():
                L.append(f"   record {str(r.ts)[:10]}: equity {r.equity:,.2f} cash {r.cash:,.2f} index {r.benchmark}")
        except Exception as ex:
            L.append(f"{m}: failed: {ex!r}")
    txt = "\n".join(L) + "\n"
    Path(args.out).write_text(txt)
    print(txt)
