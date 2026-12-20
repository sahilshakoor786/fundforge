"""Event trader (paper): buys right after a strong news event, sells a few days later.

Runs as its own service (`event-run`), separate from the main engine, with its own
paper accounts NSE_EV and US_EV, so a bug here can never touch the main bot.

Loop (every `poll_minutes`):
  1. fetch today's filings: BSE (India, every listed company) and SEC 8-K (US)
  2. keep events whose kind, size and liquidity passed the event study
  3. market open  -> buy now at the latest price (skip stocks already up too much today)
     market closed -> queue the buy for 10 minutes after the next open
  4. sell each position after `hold_days` trading days, 20 minutes before the close
"""
from __future__ import annotations

import json
import logging
import math
import time as _time
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd

from ..data.prices import YFinanceProvider
from ..execution.paper import PaperBroker
from ..markets import Market
from ..storage import Store
from . import sources

log = logging.getLogger(__name__)


class EventTrader:
    def __init__(self, cfg):
        self.cfg = cfg
        self.ec = cfg.get("events", {}) or {}
        self.store = Store(cfg.resolve(self.ec.get("db_path", "data/events_paper.db")))
        self.prov = YFinanceProvider(Path(cfg.get("data.cache_dir", "data/cache")) / "events_live", chunk=40, pause_s=0.5)
        self.markets: dict[str, Market] = {}
        self.brokers: dict[str, PaperBroker] = {}
        for m, mc in (self.ec.get("markets") or {}).items():
            if not mc.get("enabled", True):
                continue
            self.markets[m] = Market.from_config(m, cfg.market(m))
            self.brokers[m] = PaperBroker(f"{m}_EV", self.store, float(mc.get("capital", 0)),
                                          cost_bps_per_side=float(mc.get("cost_bps_per_side", 15)),
                                          slippage_bps=float(mc.get("slippage_bps", 10)))
        self.reports = Path(cfg.resolve(cfg.get("report_path", "reports/x.html"))).parent / "daily"
        self.reports.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------ helpers
    def _mc(self, m: str) -> dict:
        return (self.ec.get("markets") or {}).get(m, {})

    def _kv(self, key, default=None):
        return self.store.kv_get(key, default)

    def _log_line(self, m: str, msg: str) -> None:
        day = self.markets[m].now().date().isoformat()
        with open(self.reports / f"{day}_{m}_EVENTS.txt", "a") as f:
            f.write(f"{self.markets[m].now():%H:%M} {msg}\n")
        log.info("[%s events] %s", m, msg)

    def _session_open(self, m: str) -> bool:
        mk = self.markets[m]
        now = mk.now()
        return mk.is_trading_day(now.date()) and mk.open <= now.time() < mk.close

    def _minutes_to_close(self, m: str) -> float:
        mk = self.markets[m]
        now = mk.now()
        close = now.replace(hour=mk.close.hour, minute=mk.close.minute, second=0, microsecond=0)
        return (close - now).total_seconds() / 60

    def _minutes_since_open(self, m: str) -> float:
        mk = self.markets[m]
        now = mk.now()
        op = now.replace(hour=mk.open.hour, minute=mk.open.minute, second=0, microsecond=0)
        return (now - op).total_seconds() / 60

    # ------------------------------------------------------------ events
    def fetch_new(self, m: str) -> list[dict]:
        today = self.markets[m].now().date()
        try:
            if m == "NSE":
                evs = sources.fetch_bse(today - timedelta(days=1), today, sources.BSE_SUBCATS, pause=0.3)
            else:
                ua = self.ec.get("sec_user_agent", "FundForge Research sahilshakoor786@users.noreply.github.com")
                evs = sources.fetch_sec(today - timedelta(days=1), today, ua, pause=0.2)
        except Exception as e:
            log.warning("event fetch failed for %s: %s", m, e)
            return []
        seen = set(self._kv(f"seen:{m}", []))
        boot = not self._kv(f"bootstrapped:{m}", False)
        new = []
        for e in evs:
            key = f"{e['ticker']}|{e['ts']}|{e['kind']}"
            if key in seen:
                continue
            seen.add(key)
            new.append(e)
        self.store.kv_set(f"seen:{m}", sorted(seen)[-5000:])
        if boot:  # first run: everything already published is old news
            self.store.kv_set(f"bootstrapped:{m}", True)
            return []
        return new

    def passes(self, m: str, e: dict) -> tuple[bool, str]:
        mc = self._mc(m)
        kinds = mc.get("kinds") or []
        if e["direction"] <= 0:
            return False, "bad news (we never short)"
        if kinds and e["kind"] not in kinds:
            return False, f"event type {e['kind']} not traded (study showed no edge)"
        hist = self.prov.history([e["ticker"]], date.today() - timedelta(days=45))
        df = hist.get(e["ticker"])
        if df is None or len(df) < 10:
            return False, "no price data"
        adv = float((df["close"] * df["volume"]).tail(20).mean())
        unit = 1e7 if m == "NSE" else 1e6
        if adv / unit < float(mc.get("min_adv", 0)):
            return False, f"too thinly traded ({adv / unit:,.1f} per day)"
        min_pct = float(mc.get("min_order_pct", 0) or 0)
        if min_pct > 0:
            amt = e.get("amount_local")
            if amt is None or (isinstance(amt, float) and math.isnan(amt)):
                return False, "order value not stated"
            try:
                import yfinance as yf
                cap = float(yf.Ticker(e["ticker"]).fast_info["market_cap"] or 0)
            except Exception:
                cap = 0
            if cap <= 0:
                return False, "company value unknown"
            pct = 100 * amt / (cap / unit)
            if pct < min_pct:
                return False, f"order only {pct:.1f}% of company value"
        return True, "ok"

    # ------------------------------------------------------------ trading
    def _price(self, t: str) -> float | None:
        try:
            p = self.prov.latest_prices([t]).get(t)
            return float(p) if p and p > 0 else None
        except Exception:
            return None

    def buy(self, m: str, e: dict) -> None:
        mc = self._mc(m)
        br = self.brokers[m]
        pos = br.positions()
        if e["ticker"] in pos:
            return
        if len(pos) >= int(mc.get("max_positions", 5)):
            self._log_line(m, f"SKIP {e['ticker']}: already holding {len(pos)} (max)")
            return
        px = self._price(e["ticker"])
        if not px:
            self._log_line(m, f"SKIP {e['ticker']}: no live price")
            return
        hist = self.prov.history([e["ticker"]], date.today() - timedelta(days=10))
        df = hist.get(e["ticker"])
        if df is not None and len(df) >= 2:
            prev = float(df["close"].iloc[-2] if df.index[-1].date() == date.today() else df["close"].iloc[-1])
            up = px / prev - 1
            if up > float(mc.get("max_up_today", 0.08)):
                self._log_line(m, f"SKIP {e['ticker']}: already up {up:.1%} today (move mostly priced in / circuit risk)")
                return
        equity = br.cash() + sum(q * (self._price(t) or 0) for t, q in pos.items())
        budget = min(br.cash() * 0.98, equity * float(mc.get("position_pct", 0.2)))
        qty = budget / px
        qty = math.floor(qty * 1e4) / 1e4 if mc.get("fractional") else math.floor(qty)
        if qty <= 0:
            self._log_line(m, f"SKIP {e['ticker']}: price {px:,.2f} too high for budget {budget:,.0f}")
            return
        cid = f"EV-{m}-{date.today()}-{e['ticker']}-BUY"
        if self.store.order_exists(cid):
            return
        r = br.place(e["ticker"], "BUY", qty, px, cid)
        self.store.record_order(f"{m}_EV", e["ticker"], "BUY", qty, r.avg_price or px, r.status,
                                f"{e['kind']}: {e['headline'][:150]}", "paper", cid)
        if r.ok:
            held = self._kv(f"held:{m}", {})
            held[e["ticker"]] = {"entry": date.today().isoformat(), "kind": e["kind"], "px": r.avg_price,
                                 "headline": e["headline"][:200]}
            self.store.kv_set(f"held:{m}", held)
        self._log_line(m, f"BUY {qty:g} {e['ticker']} @ {px:,.2f} [{r.status}] — {e['kind']}: {e['headline'][:120]}")

    def exits(self, m: str) -> None:
        mc = self._mc(m)
        held = self._kv(f"held:{m}", {})
        if not held:
            return
        mk = self.markets[m]
        hold = int(mc.get("hold_days", 3))
        br = self.brokers[m]
        pos = br.positions()
        for t, info in list(held.items()):
            entry = date.fromisoformat(info["entry"])
            days = pd.bdate_range(entry, mk.now().date())
            ntrade = sum(1 for d in days if mk.is_trading_day(d.date()))  # includes entry day
            if ntrade < hold or t not in pos:
                if t not in pos:
                    held.pop(t, None)
                continue
            px = self._price(t)
            if not px:
                continue
            cid = f"EV-{m}-{date.today()}-{t}-SELL"
            if self.store.order_exists(cid):
                continue
            r = br.place(t, "SELL", pos[t], px, cid)
            self.store.record_order(f"{m}_EV", t, "SELL", pos[t], r.avg_price or px, r.status,
                                    f"exit after {hold} days", "paper", cid)
            pnl = (r.avg_price or px) / float(info.get("px") or px) - 1
            self._log_line(m, f"SELL {pos[t]:g} {t} @ {px:,.2f} [{r.status}] after {hold} days, {pnl:+.1%}")
            if r.ok:
                held.pop(t, None)
        self.store.kv_set(f"held:{m}", held)

    def mark(self, m: str) -> None:
        br = self.brokers[m]
        pos = br.positions()
        eq = br.cash() + sum(q * (self._price(t) or 0) for t, q in pos.items())
        self.store.record_equity(f"{m}_EV", eq, br.cash(), None, "paper")
        self._log_line(m, f"EOD equity {eq:,.2f} (cash {br.cash():,.2f}, {len(pos)} positions: {', '.join(pos) or 'none'})")

    # ------------------------------------------------------------ loop
    def step(self) -> None:
        for m in self.markets:
            mk = self.markets[m]
            day = mk.now().date().isoformat()
            new = self.fetch_new(m)
            queue = self._kv(f"queue:{m}", [])
            for e in new:
                ok, why = self.passes(m, e)
                if not ok:
                    self.store.kv_set(f"lastskip:{m}", f"{e['ticker']}: {why}")
                    continue
                e2 = {k: (str(v) if isinstance(v, pd.Timestamp) else v) for k, v in e.items()}
                if self._session_open(m) and self._minutes_to_close(m) > 30:
                    self.buy(m, e2)
                else:
                    queue.append(e2)
                    self._log_line(m, f"QUEUED for next open: {e['ticker']} — {e['kind']}: {e['headline'][:100]}")
            if self._session_open(m) and self._minutes_since_open(m) >= 10 and queue:
                for e in queue:
                    self.buy(m, e)
                queue = []
            self.store.kv_set(f"queue:{m}", queue[-50:])
            if self._session_open(m) and self._minutes_to_close(m) <= 20:
                self.exits(m)
            if (not self._session_open(m)) and mk.is_trading_day(mk.now().date()) and mk.now().time() > mk.close \
                    and self._kv(f"marked:{m}") != day:
                self.mark(m)
                self.store.kv_set(f"marked:{m}", day)
        self.store.kv_set("events_heartbeat", datetime.utcnow().isoformat())

    def run_forever(self) -> None:
        poll = max(3, int(self.ec.get("poll_minutes", 10))) * 60
        log.info("event trader started (paper): %s", ", ".join(self.markets))
        while True:
            try:
                self.step()
            except Exception:
                log.exception("event trader step failed; retrying next poll")
            _time.sleep(poll)


def cmd_event_run(cfg, args) -> None:
    if cfg.get("mode") != "paper":
        raise SystemExit("event trader runs in paper mode only")
    EventTrader(cfg).run_forever()
