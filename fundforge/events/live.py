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
import re
import time as _time
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from ..data.lots import lots_for
from ..data.prices import YFinanceProvider
from ..execution.paper import PaperBroker
from ..markets import Market
from ..storage import Store
from . import sources
from .classify import classify, kind_bucket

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
            bps = float(mc.get("cost_bps_per_side", 15))
            self.brokers[m] = PaperBroker(f"{m}_EV", self.store, float(mc.get("capital", 0)),
                                          cost_bps_per_side=bps, slippage_bps=float(mc.get("slippage_bps", 10)),
                                          terms={**cfg.market(m), "cost_bps_per_side": bps},     # flat and minimum fees too
                                          today=lambda m=m: self.markets[m].now().date(), tz=self.markets[m].tz)
        self.reports = Path(cfg.resolve(cfg.get("report_path", "reports/x.html"))).parent / "daily"
        self.reports.mkdir(parents=True, exist_ok=True)
        self.data_dir = Path(cfg.resolve(cfg.get("data.cache_dir", "data/cache"))).parent
        self.store.execute("""CREATE TABLE IF NOT EXISTS news_live (ticker TEXT, market TEXT, ts TEXT, title TEXT,
                              url TEXT, source TEXT, kind TEXT, direction INTEGER, pred1 REAL, pred3 REAL,
                              PRIMARY KEY (ticker, url))""")
        try:
            self.store.execute("ALTER TABLE news_live ADD COLUMN seen_at TEXT")
        except Exception:
            pass   # already there
        self._matcher = None
        self._model = None
        self._model_mtime = 0.0

    def matcher(self):
        if self._matcher is None:
            from .live_news import NSEMatcher
            self._matcher = NSEMatcher(self.data_dir / "nse_equity_list.csv")
        return self._matcher

    def model(self):
        """The trained news model, reloaded when retrained; None unless it passed its test."""
        p = self.data_dir / "models" / "news_model.joblib"
        if not p.exists():
            return None
        if p.stat().st_mtime != self._model_mtime:
            import joblib
            try:
                self._model = joblib.load(p)
                self._model_mtime = p.stat().st_mtime
            except Exception as e:
                log.warning("news model load failed: %s", e)
                self._model = None
        if self._model and (self._model.get("pass") or self.ec.get("trade_without_model_pass", False)):
            return self._model
        return None

    def predict(self, m: str, ticker: str, titles: list[str]) -> tuple[float, float] | None:
        """Model forecast of return vs index over 1 and 3 days for buying now."""
        mdl = self.model()
        if not mdl:
            return None
        from .news_model import KINDS, _features
        hist = self.prov.history([ticker], date.today() - timedelta(days=60))
        df = hist.get(ticker)
        if df is None or len(df) < 25:
            return None
        c, v = df["close"].values, df["volume"].values
        px = self._price(ticker) or float(c[-1])
        evs = [classify(x) for x in titles]
        n_today = len(titles)
        past = self.store.query_df("SELECT COUNT(*) AS n FROM news_live WHERE ticker=? AND ts >= ?",
                                   (ticker, (datetime.utcnow() - timedelta(days=20)).isoformat()))
        base = max(float(past["n"].iloc[0]) / 20.0, 1.0) if len(past) else 1.0
        row = {"market": m, "text": " || ".join(titles[:30]), "n": n_today, "buzz": n_today / base,
               "gap": px / float(c[-1]) - 1, "mom5": c[-1] / c[-6] - 1, "mom20": c[-1] / c[-21] - 1,
               "liq": math.log1p(float((c[-20:] * v[-20:]).mean())), "net_dir": sum(e.direction for e in evs if e)}
        for k in KINDS:
            row[f"k_{k}"] = sum(1 for e in evs if e and kind_bucket(e.kind) == k)
        X = pd.DataFrame([row])
        out = []
        for tgt in ("ar1", "ar3"):
            reg, scaler = mdl["models"][tgt]
            Xs, _ = _features(X, scaler)
            out.append(float(reg.predict(Xs)[0]))
        return out[0], out[1]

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
        return mk.is_trading_day(now.date()) and mk.open <= now.time() < mk.close_on(now.date())

    def _minutes_to_close(self, m: str) -> float:
        mk = self.markets[m]
        now = mk.now()
        c = mk.close_on(now.date())
        close = now.replace(hour=c.hour, minute=c.minute, second=0, microsecond=0)
        return (close - now).total_seconds() / 60

    def _minutes_since_open(self, m: str) -> float:
        mk = self.markets[m]
        now = mk.now()
        op = now.replace(hour=mk.open.hour, minute=mk.open.minute, second=0, microsecond=0)
        return (now - op).total_seconds() / 60

    # ------------------------------------------------------------ events
    def fetch_new(self, m: str) -> list[dict]:
        """New headlines since the last poll, matched to tickers and stored for retraining."""
        from ..data.universe import UNIVERSES
        from . import live_news

        try:
            if m == "NSE":
                rows = live_news.india_headlines(self.matcher())
            else:
                uni = {"US": "us_large", "HK": "hk_china"}[m]
                rows = live_news.google_headlines(UNIVERSES[uni], m, hours=6)
        except Exception as e:
            log.warning("headline fetch failed for %s: %s", m, e)
            return []
        boot = not self._kv(f"bootstrapped:{m}", False)
        new = []
        for it in rows:
            ev = classify(it["title"])
            cur = self.store.execute(
                "INSERT OR IGNORE INTO news_live (ticker, market, ts, title, url, source, kind, direction, seen_at) "
                "VALUES (?,?,?,?,?,?,?,?,?)",
                (it["ticker"], m, it["ts"].isoformat(), it["title"][:300], it["url"], it["source"],
                 ev.kind if ev else None, ev.direction if ev else 0, datetime.utcnow().isoformat()))
            if cur.rowcount and not boot:
                new.append({"ticker": it["ticker"], "market": m, "ts": it["ts"], "source": it["source"],
                            "kind": ev.kind if ev else "news", "direction": ev.direction if ev else 0,
                            "strength": ev.strength if ev else 0.0, "amount_local": None,
                            "headline": it["title"][:300]})
        if boot:
            self.store.kv_set(f"bootstrapped:{m}", True)
        return new

    GENERIC = {"inc", "corp", "corporation", "company", "holdings", "group", "international", "limited", "ltd",
               "the", "and", "class", "plc", "technologies", "industries"}

    def about_company(self, m: str, e: dict) -> bool:
        """Headline names the company (search results also bring airports, sports teams, rivals...)."""
        if m == "NSE":
            return True                      # Indian feeds are matched by company name already
        from ..data.universe import UNIVERSES
        from .news_model import MARKET_UNIVERSE
        name = UNIVERSES[MARKET_UNIVERSE[m]].get(e["ticker"], "")
        words = [w for w in re.findall(r"[a-z0-9&]+", name.lower()) if len(w) >= 3 and w not in self.GENERIC][:2]
        text = str(e.get("headline", "")).lower()
        tokens = re.findall(r"[a-z0-9&]+", text)
        # the company must be the SUBJECT: named in the first 4 words ("Carnival target raised by
        # Goldman Sachs" is news about Carnival, not Goldman), or tagged by its ticker anywhere
        if any(w in tokens[:4] for w in words):
            return True
        tick = e["ticker"].split(".")[0].lower()
        return bool(re.search(rf"(\(|\$|nasdaq:\s*|nyse:\s*){re.escape(tick)}\b", text))

    # A question or a look back is not news: the price moved long ago ("NVIDIA stock price rises 12.50% SINCE
    # Huang's return, after the initial 31.5% rally" cost this pot $2.40 on 22 Dec 2026).
    OLD_STORY = re.compile(r"^\W*(is|are|can|could|should|will|would|why|what|how|does|did|do|has|have|here'?s|if)\b|\?\s*(-|$)|"
                           r"\bsince\b|\bafter the (initial|recent)\b|\b(stock|share)s? (price )?(rises?|falls?|jumps?|drops?|soars?|"
                           r"surges?|slides?|gains?|is up|is down)\b", re.I)

    def unproven_allowed(self, m: str) -> bool:
        """May an unproven news rule spend (pretend) money today? Only until events.unproven_until."""
        until = str(self.ec.get("unproven_until") or "9999-12-31")
        return bool(self.ec.get("trade_without_model_pass", False)) and self.markets[m].now().date().isoformat() <= until

    def unproven_ok(self, m: str, e: dict) -> tuple[bool, str]:
        """With an unproven model, act only on a real positive business event about the company itself."""
        if (self._model or {}).get("pass"):
            return True, "ok"
        if e.get("kind") == "panic_dip":
            return True, "ok"
        if not self.unproven_allowed(m):
            return False, "the news rule failed its test on unseen years: recording only, no money"
        if self.OLD_STORY.search(re.sub(r"^\[[^\]]*\]\s*", "", str(e.get("headline", "")))):
            return False, "old story or a question, not fresh news"
        if not e.get("direction", 0) > 0 or e.get("kind") in (None, "news"):
            return False, "no clear good-news event (unproven model needs one)"
        if not self.about_company(m, e):
            return False, "headline is not about the company"
        return True, "ok"

    def passes(self, m: str, e: dict) -> tuple[bool, str]:
        mc = self._mc(m)
        if mc.get("use_news_model", True):
            titles = self.store.query_df(
                "SELECT title FROM news_live WHERE ticker=? AND ts >= ? ORDER BY ts DESC LIMIT 30",
                (e["ticker"], (datetime.utcnow() - timedelta(hours=18)).isoformat()))["title"].tolist() or [e["headline"]]
            uniq, keys = [], set()
            for x in titles:                       # one story copied by many sites counts once
                k = re.sub(r"[^a-z0-9 ]", "", x.lower())[:60]
                if k not in keys:
                    keys.add(k)
                    uniq.append(x)
            pred = self.predict(m, e["ticker"], uniq)
            if pred is None:
                return False, "news model has not passed its test yet (recording only)"
            self.store.execute("UPDATE news_live SET pred1=?, pred3=? WHERE ticker=? AND title=?",
                               (pred[0], pred[1], e["ticker"], e["headline"]))      # kept as its live record either way
            ok, why = self.unproven_ok(m, e)
            if not ok:
                return False, why
            need = float(mc.get("min_pred3", 0.01))
            tag = "model"
            if not (self._model or {}).get("pass"):
                # unproven model (pretend money only): trade just its strongest calls -
                # top 20% of its recent forecasts and above the round-trip cost
                need = float(mc.get("min_pred3_unproven", 0.004))
                recent = self.store.query_df("SELECT pred3 FROM news_live WHERE pred3 IS NOT NULL "
                                             "AND market=? ORDER BY rowid DESC LIMIT 300", (m,))["pred3"]
                if len(recent) >= 30:
                    need = max(need, float(recent.quantile(0.8)))
                tag = "unproven model"
            if pred[1] < need:
                return False, f"{tag} expects only {pred[1]:+.2%} over 3 days (needs {need:+.2%})"
            e["headline"] = f"[{tag} +{pred[1]:.1%}/3d] " + e["headline"]
        else:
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
        n_news = sum(1 for t in pos if t != mc.get("park"))
        if n_news >= int(mc.get("max_positions", 5)):
            self._log_line(m, f"SKIP {e['ticker']}: already holding {n_news} (max)")
            return
        # lock a stock that lost money twice in the last 30 days (idea from freqtrade's LowProfitPairs)
        recent = [d for d in self._kv(f"losses:{m}:{e['ticker']}", []) if d >= (date.today() - timedelta(days=30)).isoformat()]
        if len(recent) >= int(mc.get("loss_lock_count", 2)):
            self._log_line(m, f"SKIP {e['ticker']}: lost money on it {len(recent)} times in 30 days (locked)")
            return
        px = self._price(e["ticker"])
        if not px:
            self._log_line(m, f"SKIP {e['ticker']}: no live price")
            return
        ref = e.get("ref_px")
        if ref and px > ref * (1 + float(mc.get("max_gap_from_signal", 0.05))):
            self._log_line(m, f"CANCEL {e['ticker']}: opened {px / ref - 1:+.1%} above the price when we saw the news "
                              f"(the move happened before we could buy)")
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
        want = equity * float(mc.get("position_pct", 0.2))
        lot = lots_for(self.cfg, m)[e["ticker"]]

        def units(money: float) -> float:
            return math.floor(money / px * 1e4) / 1e4 if mc.get("fractional") else math.floor(money / px / lot) * lot
        if units(want) <= 0:                                  # before any fund is sold (28 Dec: sold the fund for a share too dear to buy)
            self._log_line(m, f"SKIP {e['ticker']}: {lot:g} at {px:,.2f} is too much for budget {want:,.0f}")
            return
        if br.cash() * 0.98 < want:
            self.unpark(m, want / 0.98 - br.cash(), e["ticker"])
        qty = units(min(br.cash() * 0.98, want))
        if qty <= 0:
            self._log_line(m, f"SKIP {e['ticker']}: not enough cash")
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
                                 "headline": e["headline"][:200], "hold": int(e.get("hold") or 0)}
            self.store.kv_set(f"held:{m}", held)
        self._log_line(m, f"BUY {qty:g} {e['ticker']} @ {px:,.2f} [{r.status}] — {e['kind']}: {e['headline'][:120]}")

    # ------------------------------------------------------------ idle money
    def park_plan(self, m: str) -> tuple[str, float, float, float] | None:
        """(fund, units, price, idle money) the pot would buy now, or None without a price or a fund."""
        mc, br = self._mc(m), self.brokers[m]
        fund = mc.get("park")
        px = self._price(fund) if fund else None
        if not px:
            return None
        equity = br.cash() + sum(q * (self._price(t) or 0) for t, q in br.positions().items())
        idle = br.cash() - 0.02 * equity
        lot = lots_for(self.cfg, m)[fund]
        qty = idle / (px * 1.004)
        qty = math.floor(qty * 1e4) / 1e4 if mc.get("fractional") else math.floor(qty / lot) * lot
        return fund, (qty if qty > 0 and qty * px >= 0.05 * equity else 0.0), px, max(idle, 0.0)

    def park(self, m: str) -> None:
        """Once a day: money that no news trade needs goes into the index fund instead of lying idle."""
        day = self.markets[m].now().date().isoformat()
        if day < str(self.ec.get("park_from") or "9999") or self._kv(f"parked:{m}") == day:
            return
        plan = self.park_plan(m)
        if not plan:
            return                                            # no live price: try again at the next look
        fund, qty, px, _ = plan
        self.store.kv_set(f"parked:{m}", day)
        cid = f"EV-{m}-{day}-{fund}-BUY"
        if qty <= 0 or self.store.order_exists(cid):
            return
        r = self.brokers[m].place(fund, "BUY", qty, px, cid)
        self.store.record_order(f"{m}_EV", fund, "BUY", qty, r.avg_price or px, r.status, "idle money into the index fund", "paper", cid)
        self._log_line(m, f"BUY {qty:g} {fund} @ {px:,.2f} [{r.status}] - idle money into the index fund")

    def unpark(self, m: str, need: float, why: str) -> None:
        """Sell just enough of the fund to pay for a trade."""
        mc, br = self._mc(m), self.brokers[m]
        fund = mc.get("park")
        have = br.positions().get(fund, 0.0) if fund else 0.0
        px = self._price(fund) if have > 0 else None
        if not px:
            return
        lot = lots_for(self.cfg, m)[fund]
        q = need / (px * 0.996)
        q = min(have, math.ceil(q * 1e4) / 1e4 if mc.get("fractional") else math.ceil(q / lot) * lot)
        cid = f"EV-{m}-{self.markets[m].now().date()}-{fund}-SELL-{why}"
        if q <= 0 or self.store.order_exists(cid):
            return
        r = br.place(fund, "SELL", q, px, cid)
        self.store.record_order(f"{m}_EV", fund, "SELL", q, r.avg_price or px, r.status, f"to pay for {why}", "paper", cid)
        self._log_line(m, f"SELL {q:g} {fund} @ {px:,.2f} [{r.status}] - to pay for {why}")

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
            h = int(info.get("hold") or hold)
            if ntrade < h or t not in pos:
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
                                    f"exit after {h} days ({info.get('kind', '')})", "paper", cid)
            pnl = (r.avg_price or px) / float(info.get("px") or px) - 1
            self._log_line(m, f"SELL {pos[t]:g} {t} @ {px:,.2f} [{r.status}] after {h} days, {pnl:+.1%} ({info.get('kind', '')})")
            if r.ok:
                held.pop(t, None)
                if pnl < 0:
                    losses = self._kv(f"losses:{m}:{t}", []) + [date.today().isoformat()]
                    self.store.kv_set(f"losses:{m}:{t}", losses[-10:])
        self.store.kv_set(f"held:{m}", held)

    def _close_price(self, t: str, day: date) -> float | None:
        """The official closing price of that day; the last price seen only when it is not out yet."""
        try:
            df = self.prov.history([t], day - timedelta(days=10)).get(t)
            if df is not None and len(df) and df.index[-1].date() == day and float(df["close"].iloc[-1]) > 0:
                return float(df["close"].iloc[-1])
        except Exception:
            pass
        return self._price(t)

    def mark(self, m: str) -> None:
        br = self.brokers[m]
        pos = br.positions()
        today = self.markets[m].now().date()
        prices = {t: (self._close_price(t, today) or 0) for t in pos}
        eq = br.cash() + sum(q * prices[t] for t, q in pos.items())
        prev = self.store.equity_curve(f"{m}_EV")
        self.store.record_equity(f"{m}_EV", eq, br.cash(), None, "paper")
        self._log_line(m, f"EOD equity {eq:,.2f} (cash {br.cash():,.2f}, {len(pos)} positions: {', '.join(pos) or 'none'})")
        try:   # same shape as the main bot's daily JSON, for the email
            import json
            from ..data.universe import UNIVERSES
            from .news_model import MARKET_UNIVERSE
            cap = float((self.ec.get("markets") or {}).get(m, {}).get("capital", 0)) or eq
            day = self.markets[m].now().date().isoformat()
            last = float(prev["equity"].iloc[-1]) if len(prev) else cap
            from ..pipeline import FUND_NAMES
            names = {**FUND_NAMES, **UNIVERSES.get(MARKET_UNIVERSE.get(m, ""), {})}
            held = self.store.get_positions(f"{m}_EV")
            orders = self.store.query_df("SELECT ticker, side, qty, price, status, reason FROM orders "
                                         "WHERE market=? AND ts LIKE ?", (f"{m}_EV", day + "%"))
            summary = {"market": m, "currency": self.cfg.market(m).get("currency", ""), "starting_capital": cap,
                       "day": day, "equity": eq, "cash": br.cash(), "day_pnl": eq - last,
                       "day_pct": eq / last - 1 if last else 0, "total_pnl": eq - cap,
                       "total_pct": eq / cap - 1 if cap else 0,
                       "positions": [{"ticker": t, "name": names.get(t, t), "qty": q,
                                      "avg_price": held.get(t, (q, 0))[1], "last": prices[t],
                                      "pnl_pct": prices[t] / held[t][1] - 1 if held.get(t) and held[t][1] else 0}
                                     for t, q in pos.items()],
                       "orders": orders.to_dict("records")}
            (self.reports / f"{day}_{m}_EV.json").write_text(json.dumps([summary], default=str, indent=1))
        except Exception:
            log.exception("news-trader daily JSON failed (%s)", m)

    # ------------------------------------------------------------ panic dips
    DIP_BENCH = {"US": "SPY", "NSE": "^NSEI", "HK": "^HSI"}

    def dip_candidates(self, m: str, today: date) -> list[dict]:
        """Followed companies that fell `drop`+ vs their index over the last 5 finished days
        (the dip study: on average they bounced back over the next 5 days), unless the
        drop came with fraud/default news (those can keep falling)."""
        from ..data.universe import UNIVERSES
        from .news_model import MARKET_UNIVERSE
        dc = self.ec.get("dip") or {}
        drop = float(dc.get("drop", 0.15))
        excl = set(self.cfg.get("risk.exclusions", []) or [])
        tick = [t for t in UNIVERSES[MARKET_UNIVERSE[m]] if t not in excl]
        bench = self.DIP_BENCH[m]
        hist = self.prov.history(tick + [bench], today - timedelta(days=30))
        bx = hist.get(bench)
        if bx is None or len(bx) < 8:
            return []
        bx = bx[bx.index.date < today]
        out = []
        for t in tick:
            df = hist.get(t)
            if df is None or len(df) < 8:
                continue
            df = df[df.index.date < today]                 # finished days only
            if len(df) < 7:
                continue
            c = df["close"]
            b = bx["close"].reindex(df.index).ffill()
            rel = (c.iloc[-1] / c.iloc[-6]) / (b.iloc[-1] / b.iloc[-6]) - 1
            if not np.isfinite(rel) or rel > -drop:       # a missing price is not a crash
                continue
            bad = self.store.query_df("SELECT COUNT(*) AS n FROM news_live WHERE ticker=? AND kind='fraud_default' "
                                      "AND ts >= ?", (t, (datetime.utcnow() - timedelta(days=7)).isoformat()))
            if len(bad) and int(bad["n"].iloc[0]) > 0:
                self._log_line(m, f"DIP SKIP {t}: fell {rel:.0%} with fraud/default news")
                continue
            out.append({"ticker": t, "kind": "panic_dip", "direction": 1, "hold": int(dc.get("hold_days", 5)),
                        "headline": f"fell {rel:.0%} vs the index in 5 days (panic-dip buy, hold {int(dc.get('hold_days', 5))} days)",
                        "rel": rel})
        return sorted(out, key=lambda e: e["rel"])

    def dip_step(self, m: str) -> None:
        dc = self.ec.get("dip") or {}
        mk = self.markets[m]
        day = mk.now().date()
        if not dc.get("enabled") or self._kv(f"dip_done:{m}") == day.isoformat():
            return
        self.store.kv_set(f"dip_done:{m}", day.isoformat())
        held = self._kv(f"held:{m}", {})
        n_dip = sum(1 for v in held.values() if v.get("kind") == "panic_dip")
        cands = self.dip_candidates(m, day)
        self._log_line(m, f"DIP scan: {len(cands)} panic drops today" +
                       (": " + ", ".join(f"{e['ticker']} {e['rel']:.0%}" for e in cands[:5]) if cands else ""))
        for e in cands:
            if n_dip >= int(dc.get("max_positions", 2)):
                break
            if e["ticker"] in held:
                continue
            self.buy(m, {k: v for k, v in e.items() if k != "rel"})
            if e["ticker"] in self._kv(f"held:{m}", {}):
                n_dip += 1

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
                    if any(q.get("ticker") == e["ticker"] for q in queue):
                        continue                         # one queued buy per company
                    e2["ref_px"] = self._price(e["ticker"])
                    e2["detected"] = datetime.utcnow().isoformat()
                    queue.append(e2)
                    self._log_line(m, f"QUEUED for next open: {e['ticker']} — {e['kind']}: {e['headline'][:100]}")
            if self._session_open(m) and self._minutes_since_open(m) >= 10 and self._minutes_to_close(m) > 30:
                try:
                    self.dip_step(m)
                except Exception:
                    log.exception("dip scan failed (%s)", m)
            if self._session_open(m) and self._minutes_since_open(m) >= 10 and queue:
                for e in queue:
                    ok, why = self.unproven_ok(m, e)
                    if ok:
                        self.buy(m, e)
                    else:
                        self._log_line(m, f"DROP queued {e['ticker']}: {why} — {str(e.get('headline', ''))[:80]}")
                queue = []
            self.store.kv_set(f"queue:{m}", queue[-50:])
            if self._session_open(m) and self._minutes_since_open(m) >= 30 and self._minutes_to_close(m) > 30:
                try:
                    self.park(m)
                except Exception:
                    log.exception("parking idle money failed (%s)", m)
            if self._session_open(m) and self._minutes_to_close(m) <= 20:
                self.exits(m)
            now = mk.now()       # some time after the close, like the main bot: the final price comes late
            end = mk.close_on(now.date())
            late = (now.hour * 60 + now.minute) - (end.hour * 60 + end.minute) >= mk.final_after
            if (not self._session_open(m)) and mk.is_trading_day(now.date()) and late \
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


def cmd_park_check(cfg, args) -> None:
    """What the idle news money would buy right now. Reads prices, places nothing."""
    tr = EventTrader(cfg)
    print(f"=== idle news money: what it would buy from {tr.ec.get('park_from')} (nothing placed) ===")
    for m in tr.markets:
        p = tr.park_plan(m)
        cash = tr.brokers[m].cash()
        if not p:
            print(f"{m}: PROBLEM: no price for {tr._mc(m).get('park')}")
            continue
        fund, q, px, _ = p
        print(f"{m}: cash {cash:,.2f}: BUY {q:g} {fund} @ {px:,.2f} = {q * px:,.2f}, left in cash {cash - q * px:,.2f}")
