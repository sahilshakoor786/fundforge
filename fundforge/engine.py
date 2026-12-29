"""The 24/7 autonomous engine.

One process, one loop. Every `poll` seconds it asks "what is due now?":

  news       every news.interval_minutes, around the clock (news never sleeps)
  daily      once per market session, 20 min after that market's close:
             refresh prices, mark portfolio to market, update risk guards, scan for
             manipulation, write the dashboard
  rebalance  at the market's rebalance_time, every N trading days:
             score -> target portfolio -> LLM veto (optional) -> risk checks -> orders
  retrain    weekly (Saturday): retrain each market's model

Every job is isolated: an exception is logged, alerted, and the loop carries on.
"""
from __future__ import annotations

import logging
import math
import os
import signal
import time
import traceback
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd

from .config import Config
from .data.news import NewsFetcher, score_items
from .execution.base import Broker, Throttle
from .execution.paper import PaperBroker
from .markets import Market
from .models.ranker import CrossSectionalRanker
from .notify import Emailer, Notifier
from .pipeline import MarketState, Pipeline, compute_targets, market_param
from .report import live_report
from .risk.manager import RiskManager
from .storage import Store, utcnow
from .strategy.llm_review import LLMReviewer
from .strategy.portfolio import targets_to_orders
from .surveillance.manipulation import explain

log = logging.getLogger(__name__)
LIVE_ENV = "FUNDFORGE_LIVE"
LIVE_PHRASE = "I_ACCEPT_THE_RISK"


class Engine:
    def __init__(self, cfg: Config, store: Store | None = None, provider=None, news_override=None):
        self.cfg = cfg
        self.mode = cfg.get("mode", "paper")
        self.store = store or Store(cfg.resolve(cfg.get("db_path", "data/fundforge.db")))
        self.notifier = Notifier(enabled=bool(cfg.get("alerts.telegram", True)))
        self.emailer = Emailer()
        self.risk = RiskManager(cfg.get("risk", {}), self.store, self.notifier)
        self.pipe = Pipeline(cfg, self.store, provider, news_override)
        self.markets = {m: Market.from_config(m, cfg.market(m)) for m in cfg.enabled_markets()}
        self.news = NewsFetcher(cfg.get("news.sources"))
        self.llm = LLMReviewer(cfg.get("llm_review.model", "claude-haiku-5-5"),
                               int(cfg.get("llm_review.max_calls_per_day", 60)), self.store)
        self._brokers: dict[str, Broker] = {}
        self._states: dict[str, MarketState] = {}
        self._stop = False
        self.sim_date: date | None = None       # set only by the replay simulator
        self._news_thread = None
        self.throttle = Throttle(float(cfg.get("risk.max_orders_per_second", 8)))

    # ------------------------------------------------------------------ brokers
    def live_allowed(self) -> tuple[bool, str]:
        if os.environ.get(LIVE_ENV) != LIVE_PHRASE:
            return False, f"environment variable {LIVE_ENV} is not set to {LIVE_PHRASE}"
        ok, report = self.live_gate()
        if not ok:
            return False, "live gate not passed:\n" + report
        return True, ""

    def ask_first(self, b: Broker) -> Broker:
        """Real money: every order becomes a slip that waits for Sahil. There is no switch to skip this."""
        from .real import AskFirst
        return AskFirst(b, self.cfg.resolve("data/real"), notify=self.notifier.send)

    def broker(self, m: str) -> Broker:
        if m in self._brokers:
            return self._brokers[m]
        mc = self.cfg.market(m)
        kind = mc.get("broker", "paper")
        live = self.mode == "live"
        if live:
            ok, why = self.live_allowed()
            if not ok:
                raise RuntimeError(f"Refusing LIVE trading: {why}")
        if kind == "alpaca":
            from .execution.alpaca import AlpacaBroker
            b: Broker = AlpacaBroker(m, live=live, throttle=self.throttle)
            if live:
                b = self.ask_first(b)
        elif kind == "openalgo" and live:
            from .execution.openalgo import OpenAlgoBroker
            b = self.ask_first(OpenAlgoBroker(m, live=True, throttle=self.throttle))
        else:
            if kind == "openalgo":
                log.info("%s: paper mode -> simulated fills (OpenAlgo is used only in live mode)", m)
            b = PaperBroker(m, self.store, float(mc.get("starting_capital", 100000)),
                            float(mc.get("cost_bps_per_side", 10)), throttle=self.throttle,
                            flat_fee_per_sell=float(mc.get("flat_fee_per_sell", 0) or 0),
                            terms=mc, today=lambda m=m: self.today(m), tz=self.markets[m].tz)
        self._brokers[m] = b
        return b

    def today(self, m: str) -> date:
        if self.sim_date:
            return self.sim_date
        return self.markets[m].now().date() if m in self.markets else date.today()

    # ------------------------------------------------------------------ model
    def model_path(self, m: str):
        return self.cfg.resolve(f"data/models/{m}.pkl")

    def get_model(self, m: str, state: MarketState, force: bool = False) -> CrossSectionalRanker:
        from .pipeline import strategy_cfg
        s = strategy_cfg(self.cfg, m)
        horizon = int(s.get("horizon_days", 20))
        every = int(s.get("model", {}).get("retrain_every_days", 20))
        # the stock list is part of the model: a new list means a fresh model
        model_cfg = {**s.get("model", {}), "universe": str(self.cfg.market(m).get("universe"))}
        path = self.model_path(m)
        last = state.dates[-1]
        if path.exists() and not force:
            mdl = CrossSectionalRanker.load(path)
            if mdl.trained_until is not None:
                age = len(state.dates[(state.dates > mdl.trained_until) & (state.dates <= last)]) - horizon
                if age < every and mdl.features == list(state.X.columns) and mdl.horizon == horizon \
                        and mdl.cfg == model_cfg:
                    return mdl
        mdl = CrossSectionalRanker(model_cfg, horizon)
        if not mdl.fit_asof(state.X, state.y_rank, last):
            raise RuntimeError(f"{m}: not enough history to train the model")
        mdl.save(path)
        self.store.execute("INSERT INTO model_runs VALUES(?,?,?,?,?,?)",
                           (utcnow(), m, int(len(state.X)), None, None, f"trained until {mdl.trained_until.date()}"))
        log.info("%s: model retrained (data until %s)", m, mdl.trained_until.date())
        return mdl

    def scores_now(self, m: str, state: MarketState, mdl: CrossSectionalRanker) -> tuple[pd.Timestamp, pd.Series]:
        from .pipeline import strategy_cfg
        pat = strategy_cfg(self.cfg, m).get("pattern")
        from .pipeline import funds_of
        if funds_of(self.cfg, m):
            return state.dates[-1], pd.Series(1.0, index=list(funds_of(self.cfg, m)))
        if pat == "ai_monthly":   # the strategy-lab AI: learns monthly from 25 measures, picks today
            from .backtest.pattern_lab import COST_PER_SIDE
            from .backtest.strategy_lab import ai_scores_now
            sc = ai_scores_now(state.panel, state.bench, state.eligible, COST_PER_SIDE.get(m, 0.002))
            return state.dates[-1], sc.rank(pct=True)
        if pat:   # a research pattern that won in the labs picks the stocks instead of the model
            from .backtest.pattern_lab import scores as pattern_scores
            sc = pattern_scores(state.panel, state.bench, only={pat})[pat]
            return state.dates[-1], sc.iloc[-1].dropna().rank(pct=True)
        smooth = int(self.cfg.get("strategy.score_smoothing_days", 5))
        d_lvl = state.X.index.get_level_values(0)
        recent = state.dates[-smooth:]
        preds = mdl.predict(state.X[d_lvl.isin(recent)])
        wide = preds.unstack()
        return state.dates[-1], wide.mean().dropna()

    # ------------------------------------------------------------------ jobs
    def job_news(self) -> int:
        if not self.cfg.get("news.enabled", True):
            return 0
        total = 0
        days = int(self.cfg.get("news.lookback_days", 7))
        for m in self.markets:
            from .data.universe import get_universe
            names = get_universe(self.cfg.market(m)["universe"])
            for t, name in names.items():
                if self._stop:
                    return total
                items = score_items(self.news.fetch(t, name, m, min(days, 3)),
                                    self.cfg.get("news.sentiment_model", "auto"))
                total += self.store.save_news(items)
        self.store.kv_set("last_news", utcnow())
        log.info("news scan stored %d new headlines", total)
        return total

    # ------------------------------------------------------------ news shocks
    def _prev_close(self, m: str, t: str, today) -> float | None:
        try:
            h = self.pipe.provider.history([t], today - timedelta(days=12)).get(t)
            if h is None or h.empty:
                return None
            h = h[h.index.date < today]
            return float(h["close"].iloc[-1]) if len(h) else None
        except Exception:
            return None

    def confirmed_bad_news(self, m: str, t: str, name: str, hours: float = 24) -> str | None:
        """Before BUYING: is there confirmed bad news about this stock (same rules as the alarm)?
        Returns a short reason, or None. (21 Dec: bought Bank of Maharashtra minutes after a fraud
        headline and the alarm sold it 35 s later.)"""
        from .events.classify import PRIMARY_SOURCES, classify
        sc = self.cfg.get("news.shock_watch", {}) or {}
        if not sc.get("enabled", False):
            return None
        kinds = set(sc.get("kinds", ["fraud_default", "mgmt_exit", "legal_trouble", "accident", "results_bad"]))
        min_sources = int(sc.get("min_sources", 2))
        now = datetime.now(timezone.utc)
        try:
            items = self.news.fetch(t, name, m, 1)
        except Exception as e:
            log.warning("pre-buy news check failed for %s: %s", t, e)
            return None
        by_kind: dict[str, list[dict]] = {}
        for it in items:
            if (now - it["published"]).total_seconds() / 3600 > hours:
                continue
            ev = classify(it["title"])
            if ev and ev.direction < 0 and ev.kind in kinds:
                by_kind.setdefault(ev.kind, []).append(it)
        for kind, its in by_kind.items():
            pubs = {str(i.get("source", "")).lower() for i in its}
            primary = any(PRIMARY_SOURCES.search(f"{i.get('source', '')} {i.get('url', '')}") for i in its)
            if len(pubs) >= min_sources or primary:
                return f"{kind} ({len(pubs)} sources): {its[0]['title'][:100]}"
        return None

    def job_shock(self) -> int:
        """Fast check (every few minutes) of the news about stocks we HOLD.

        Rules (learned the hard way from NVIDIA, Nov 2026: selling at the gap-down open
        sold at the day's low, and the stock bounced):
          - the bad news must be confirmed: 2+ independent publishers, or one company /
            exchange announcement (protects against fake or copied headlines)
          - news that damages the business itself (fraud, default, bankruptcy, licence
            cancelled...) -> sell at once, whatever the price has done
          - other shocks (CEO exit, probe, accident, profit warning) -> sell only if the
            price has NOT already fallen more than `gap_limit`; if it has, the panic is
            mostly priced in and selling into it tends to sell near the low, so we hold
          - planned CEO handovers are not shocks; sold stocks are not re-bought for `block_days`
        """
        from .data.universe import get_universe
        from .events.classify import PRIMARY_SOURCES, classify

        sc = self.cfg.get("news.shock_watch", {}) or {}
        kinds = set(sc.get("kinds", ["fraud_default", "mgmt_exit", "legal_trouble", "accident", "results_bad"]))
        severe = set(sc.get("severe_kinds", ["fraud_default"]))
        max_age = float(sc.get("max_age_minutes", 240))
        block_days = int(sc.get("block_days", 10))
        min_sources = int(sc.get("min_sources", 2))
        gap_limit = float(sc.get("gap_limit", 0.08))
        now = datetime.now(timezone.utc)
        sold = 0
        for m, mk in self.markets.items():
            if self._stop:
                break
            b = self.broker(m)
            held = b.positions()
            queue = self.store.kv_get(f"shock_queue:{m}", {}) or {}
            if held:
                names = get_universe(self.cfg.market(m)["universe"])
                acted = set(self.store.kv_get(f"shock_acted:{m}", []) or [])
                from .pipeline import funds_of
                for t in held:
                    if t in queue or self._stop or t in funds_of(self.cfg, m):   # one company's news can't sink a fund
                        continue
                    try:
                        items = self.news.fetch(t, names.get(t, t), m, 1)
                    except Exception as e:
                        log.warning("shock news fetch failed for %s: %s", t, e)
                        continue
                    by_kind: dict[str, list[dict]] = {}
                    for it in items:
                        if (now - it["published"]).total_seconds() / 60 > max_age:
                            continue
                        ev = classify(it["title"])
                        if ev and ev.direction < 0 and ev.kind in kinds:
                            by_kind.setdefault(ev.kind, []).append(it)
                    for kind, its in sorted(by_kind.items(), key=lambda kv: kv[0] not in severe):
                        pubs = {str(i.get("source", "")).lower() for i in its}
                        primary = any(PRIMARY_SOURCES.search(f"{i.get('source', '')} {i.get('url', '')}") for i in its)
                        key = f"{t}|{kind}|{now:%Y-%m-%d}"
                        if key in acted or (len(pubs) < min_sources and not primary):
                            continue
                        first = min(its, key=lambda i: i["published"])
                        queue[t] = {"kind": kind, "severe": kind in severe, "title": first["title"][:200],
                                    "published": first["published"].isoformat(), "detected": now.isoformat(),
                                    "sources": len(pubs), "key": key}
                        acted.add(key)
                        self.store.alert("WARN", f"news shock {t}: {kind} ({len(pubs)} sources): {first['title'][:150]}", m)
                        log.warning("news shock %s %s %s: %s", m, t, kind, first["title"][:150])
                        break
                self.store.kv_set(f"shock_acted:{m}", sorted(acted)[-2000:])
            local = now.astimezone(mk.tz)
            today = local.date()
            is_open = (mk.is_trading_day(today) and mk.local_dt(today, mk.open) <= local
                       < mk.local_dt(today, mk.close))
            if queue and is_open:
                for t, info in list(queue.items()):
                    q = b.positions().get(t, 0)
                    if q <= 0:
                        queue.pop(t, None)
                        continue
                    px = (b.quotes([t]) or {}).get(t)
                    if not px:
                        try:
                            px = self.pipe.provider.latest_prices([t]).get(t)
                        except Exception:
                            px = None
                    if not px:
                        continue
                    prev = self._prev_close(m, t, today)
                    move = (px / prev - 1) if prev else 0.0
                    if not info.get("severe") and move <= -gap_limit:
                        queue.pop(t, None)
                        msg = (f"⚡ News shock on {t} ({info['kind']}), but it is already {move:+.1%} today: "
                               f"holding instead of selling into the panic. {info['title'][:100]}")
                        self.store.alert("INFO", msg, m)
                        self.notifier.send(msg)
                        continue
                    cid = f"FF-{m}-{today.isoformat()}-{t}-SHOCK"
                    if self.store.order_exists(cid):
                        queue.pop(t, None)
                        continue
                    res = b.place(t, "SELL", q, px, cid)
                    self.store.record_order(
                        m, t, "SELL", q, res.avg_price or px, res.status,
                        f"news shock: {info['kind']} ({info.get('sources')} sources, published {info.get('published', '')[:16]}, "
                        f"seen {info.get('detected', '')[:16]}, move {move:+.1%}): {info['title'][:120]}",
                        self.mode, res.broker_id, cid)
                    if res.ok:
                        sold += 1
                        queue.pop(t, None)
                        self.store.kv_set(f"shock_block:{m}:{t}",
                                          (today + timedelta(days=block_days)).isoformat())
                        self.notifier.send(f"⚡ News shock — sold {q:g} {t} @ ~{px:,.2f} ({move:+.1%} today): "
                                           f"{info['title'][:120]}")
            self.store.kv_set(f"shock_queue:{m}", queue)
        self.store.kv_set("last_shock", now.isoformat())
        return sold

    def _state(self, m: str, refresh: bool = True) -> MarketState:
        if refresh or m not in self._states:
            self._states[m] = self.pipe.build(m)
        return self._states[m]

    def pattern_shadow(self, m: str, state: MarketState) -> dict | None:
        """Side test, no trades: equal money in the pattern's top 10 picks from the day it started,
        so the pattern's live record can be compared with the bot's. Picks refresh each new month."""
        sh = self.cfg.get("pattern_shadow", {}) or {}
        pats = list(sh.get("patterns") or ([sh["pattern"]] if sh.get("pattern") else []))
        if not pats or m not in sh.get("markets", []):
            return None
        out = [r for r in (self._one_shadow(m, state, p) for p in pats) if r]
        return out[0] if len(out) == 1 else (out or None)

    def _one_shadow(self, m: str, state: MarketState, pat: str) -> dict | None:
        from .backtest.pattern_lab import COST_PER_SIDE, PATTERNS, TOP_BY_TURNOVER
        from .backtest.pattern_lab import scores as pattern_scores
        d = state.dates[-1]
        close = state.panel["close"].iloc[-1]
        key = f"shadow:{m}:{pat}"
        rec = self.store.kv_get(key) or {}
        cost = COST_PER_SIDE.get(m, 0.002)
        if not rec or rec.get("month") != f"{d.year}-{d.month:02d}":
            cols = state.panel["close"].columns
            elig = state.eligible.iloc[-1].reindex(cols).fillna(False).astype(bool)
            from .pipeline import funds_of
            elig[[t for t in funds_of(self.cfg, m) if t in elig.index]] = False    # the side test is about stocks
            if m in TOP_BY_TURNOVER:
                tov = (state.panel["close"] * state.panel["volume"]).rolling(20, min_periods=15).mean().iloc[-1]
                elig &= tov.rank(ascending=False).reindex(cols) <= TOP_BY_TURNOVER[m]
            if pat in PATTERNS:
                sc = pattern_scores(state.panel, state.bench, only={pat})[pat].iloc[-1]
            else:                                   # a rule found by pattern-miner, e.g. "vol252+consist12"
                from .backtest.pattern_miner import rule_scores_now
                sc = rule_scores_now(state.panel, state.bench, pat, elig)
            excl = {x.upper() for x in self.cfg.get("risk.exclusions", [])}
            sc = sc[elig.reindex(sc.index).fillna(False).astype(bool)].dropna()
            sc = sc[[t for t in sc.index if t.upper() not in excl]]
            picks = list(sc.nlargest(10).index)
            # carry the value earned so far into the new month's picks
            growth = float(rec.get("growth", 1.0)) * (1 + self._shadow_ret(rec, close, state.panel["close"])) if rec else 1.0
            rec = {"pattern": pat, "since": rec.get("since", str(d.date())), "day": str(d.date()), "month": f"{d.year}-{d.month:02d}",
                   "growth": growth * (1 - cost), "entry": {t: float(close[t]) for t in picks},
                   "bench_start": rec.get("bench_start", float(state.bench.iloc[-1]))}
            self.store.kv_set(key, rec)
        total = float(rec["growth"]) * (1 + self._shadow_ret(rec, close, state.panel["close"])) - 1
        bench = float(state.bench.iloc[-1]) / float(rec["bench_start"]) - 1
        return {"pattern": pat, "since": rec["since"], "return_pct": total, "index_pct": bench,
                "picks": list(rec["entry"])}

    def bounce_shadow(self, m: str, state: MarketState) -> dict | None:
        """Side test, no money (luck-check finding, India only): buy the index at the close of a day it
        fell 2% or more, sell at the next close, pay a round-trip cost. Keeps a running record."""
        sh = self.cfg.get("bounce_shadow", {}) or {}
        if m not in sh.get("markets", []):
            return None
        drop, cost = float(sh.get("drop", -0.02)), float(sh.get("cost", 0.001))
        b = state.bench.dropna()
        if len(b) < 3:
            return None
        key = f"bounce:{m}"
        rec = self.store.kv_get(key) or {"since": str(b.index[-1].date()), "trades": [], "open": None}
        d, px = b.index[-1], float(b.iloc[-1])
        if rec.get("last_day") == str(d.date()):          # already handled this close
            pass
        else:
            if rec.get("open") and rec["open"]["day"] != str(d.date()):
                ret = px / float(rec["open"]["price"]) - 1 - cost
                rec["trades"].append({"day": rec["open"]["day"], "ret": ret})
                rec["open"] = None
            day_ret = px / float(b.iloc[-2]) - 1
            if day_ret <= drop and not rec.get("open"):
                rec["open"] = {"day": str(d.date()), "price": px, "fell": day_ret}
            rec["last_day"] = str(d.date())
            self.store.kv_set(key, rec)
        rets = [t["ret"] for t in rec["trades"]]
        total = float(np.prod([1 + x for x in rets]) - 1) if rets else 0.0
        return {"since": rec["since"], "trades": len(rets), "total_pct": total,
                "avg_pct": float(np.mean(rets)) if rets else None,
                "waiting": rec["open"]["day"] if rec.get("open") else None}

    @staticmethod
    def _shadow_ret(rec: dict, close: pd.Series, hist: pd.DataFrame | None = None) -> float:
        entry = dict(rec.get("entry") or {})
        day = rec.get("day") or (rec.get("since") if str(rec.get("since", ""))[:7] == rec.get("month") else None)
        if hist is not None and day:                  # after a share split the saved entry price is on the old scale
            row = hist[hist.index <= pd.Timestamp(day)]
            for t, p in entry.items():
                was = float(row[t].iloc[-1]) if len(row) and t in row else float("nan")
                if p and was == was and not 0.7 < was / p < 1.4:
                    entry[t] = was
        r = [float(close.get(t)) / p - 1 for t, p in entry.items()
             if p and close.get(t) == close.get(t)]
        return float(np.mean(r)) if r else 0.0

    def fix_ledger(self, m: str, state: MarketState) -> list[dict]:
        """Re-value recent days at their real closes, and give the risk rules the corrected history."""
        from .ledger import rebuild_equity
        d = min(state.dates[-1].date(), self.markets[m].last_completed_session())
        changes = rebuild_equity(self.store, self.cfg, m, state.panel["close"], state.bench,
                                 self.markets[m].tz, d, self.mode)
        for c in changes:
            if c["was"] is not None:
                log.warning("ledger: %s %s corrected %.2f -> %.2f", m, c["day"], c["was"], c["now"])
        curve = self.store.equity_curve(m)
        before = curve[curve["ts"].str[:10] < d.isoformat()] if len(curve) else curve
        if changes and len(before):
            start = float(self.cfg.market(m).get("starting_capital", 0))
            self.store.kv_set(f"peak:{m}", max(start, float(before["equity"].max())))
            self.store.kv_set(f"last_equity:{m}", float(before["equity"].iloc[-1]))
            self.store.kv_set(f"last_equity_day:{m}", str(before["ts"].iloc[-1])[:10])
        return changes

    def closes_ready(self, m: str, state: MarketState) -> bool:
        """Has the final price of today's session arrived for everything we hold and the index?"""
        want = self.markets[m].last_completed_session()
        if state.dates[-1].date() < want:
            return False
        need = list(self.broker(m).positions())
        bt = self.cfg.market(m).get("benchmark")
        hist = self.pipe.provider.history(need + ([bt] if bt else []), want - timedelta(days=15))
        return all(t in hist and hist[t].index[-1].date() >= want for t in need + ([bt] if bt else []))

    def job_daily(self, m: str) -> dict:
        state = self._state(m)
        if not self.sim_date and self.cfg.get("data.provider") != "synthetic" and not self.closes_ready(m, state):
            mk = self.markets[m]
            late = (mk.now() - mk.local_dt(mk.now().date(), mk.close)).total_seconds() / 60
            if 0 <= late < 180:                       # Yahoo is slow today: wait, never use an old price
                log.info("%s close: final prices not in yet, trying again shortly", m)
                self.store.kv_set(f"daily_wait:{m}", datetime.now(timezone.utc).isoformat())
                return {"waiting": True}
            self.notifier.send(f"⚠️ {m}: final closing prices never arrived today. No daily number was saved; "
                               "it will be filled in from the real close next time.")
            return {"skipped": True}
        d = state.dates[-1]
        b = self.broker(m)
        if not self.sim_date:
            try:
                self.fix_ledger(m, state)
            except Exception:
                log.exception("ledger rebuild failed")
        last_close = state.panel["close"].iloc[-1].dropna().to_dict()
        equity = b.equity(last_close)
        cash = b.cash()
        bmk = float(state.bench.iloc[-1]) if len(state.bench) else None
        self.store.record_equity(m, equity, cash, bmk, self.mode, ts=str(d.date()))
        events = self.risk.update_equity(m, equity, str(d.date()))
        # surveillance flags for today
        sv = self.cfg.get("surveillance", {})
        thr = float(sv.get("exclude_threshold", 0.55))
        today = state.manip.loc[d].dropna()
        flagged = {t: (float(s), explain(state.manip_comps, d, t)) for t, s in today.items() if s >= thr}
        if flagged:
            self.store.save_flags(m, str(d.date()), flagged)
            held = set(b.positions())
            for t, (s, why) in flagged.items():
                self.notifier.send(f"🚩 {m} {t}: manipulation score {s:.2f} ({why})"
                                   + (" — YOU HOLD THIS; it will be sold at the next rebalance" if t in held else ""),
                                   dedupe_minutes=60 * 24)
        if self.risk.kill_switch_on(m) and self.cfg.get("risk.kill_action") == "flatten":
            self.job_rebalance(m, flatten=True, state=state)
        self.write_report()
        summary = self.summary(m, state)
        summary["fx_to_inr"] = self.fx_to_inr()
        try:
            shadow = self.pattern_shadow(m, state)
            if shadow:
                summary["pattern_shadow"] = shadow
        except Exception:
            log.exception("pattern side test failed")
        try:
            bounce = self.bounce_shadow(m, state)
            if bounce:
                summary["bounce_shadow"] = bounce
        except Exception:
            log.exception("bounce side test failed")
        self.store.kv_set(f"summary:{m}:{d.date()}", summary)
        if not self.sim_date:
            from .daily_report import render_html, render_text, to_json
            text = render_text([summary], f"FundForge {m} close — {d.date()} ({self.mode})")
            out = self.cfg.resolve("reports/daily")
            out.mkdir(parents=True, exist_ok=True)
            stem = out / f"{d.date()}_{m}"
            stem.with_suffix(".json").write_text(to_json([summary]), encoding="utf-8")
            stem.with_suffix(".txt").write_text(text, encoding="utf-8")
            stem.with_suffix(".html").write_text(
                render_html([summary], f"FundForge {m} — {d.date()} ({self.mode})"), encoding="utf-8")
            try:
                self.write_email_page(out)
            except Exception:
                log.exception("email page failed")
        if self.cfg.get("alerts.daily_summary", True) and not self.sim_date:
            self.notifier.send(text)
            self.emailer.send(f"FundForge {m} {d.date()}: {summary.get('day_pct', 0):+.2%}",
                              render_html([summary], f"FundForge {m} — {d.date()} ({self.mode})"), text)
        return {"equity": equity, "events": events, "flags": len(flagged), "summary": summary}

    def fx_to_inr(self) -> dict:
        """Rupees per dollar / per HK dollar, once a day (for the 'all pots together' total)."""
        key = f"fx:{datetime.now(timezone.utc).date()}"
        fx = self.store.kv_get(key)
        if fx:
            return fx
        fx = {}
        try:
            px = self.pipe.provider.latest_prices(["INR=X", "HKDINR=X"])
            if px.get("INR=X"):
                fx["USD"] = float(px["INR=X"])
            if px.get("HKDINR=X"):
                fx["HKD"] = float(px["HKDINR=X"])
        except Exception as e:
            log.warning("exchange rates not available: %s", e)
        if len(fx) == 2:
            self.store.kv_set(key, fx)
        return fx

    def write_email_page(self, out) -> None:
        """reports/daily/<today>_EMAIL.html: the latest close of every market + the news trader."""
        import json
        from .email_report import render_email
        main, news, fx = [], [], {}
        for m in self.cfg.enabled_markets():
            for kind, bucket in (("", main), ("_EV", news)):
                files = sorted(out.glob(f"20??-??-??_{m}{kind}.json"))
                if files:
                    d = json.loads(files[-1].read_text())
                    bucket += d
                    fx = fx or (d[0].get("fx_to_inr") or {})
        day = datetime.now(timezone.utc).date()
        (out / f"{day}_EMAIL.html").write_text(
            render_email(main, news, f"Latest close of each market — {day}", fx), encoding="utf-8")

    def summary(self, m: str, state: MarketState | None = None) -> dict:
        from .daily_report import market_summary
        return market_summary(self.store, self.cfg, m, state or self._states.get(m))

    def drop_wasteful_sells(self, m: str, orders: list, day: str, must_go: set[str]) -> list:
        """A share bought only days ago is not swapped again when the sale would cost more than 0.4% of it
        (22 Dec: two such quick sales were most of India's loss). Bad news and manipulation flags still sell."""
        mc = self.cfg.market(m)
        keep_days = int(mc.get("min_hold_days", 0) or 0)
        if not keep_days:
            return orders
        from .fees import fee_terms, filled, order_fee
        k = fee_terms(mc, day)
        bought = {t: d for d, t, side, _, _ in filled(self.store, m, self.markets[m].tz) if side == "BUY"}
        out = []
        for o in orders:
            if o.side == "SELL" and o.ticker in bought and o.ticker not in must_go:
                share = order_fee("SELL", o.qty, o.ref_price, k["cost"], k["flat"], k["min_fee"]) / (o.qty * o.ref_price)
                age = self._trading_days_since(m, bought[o.ticker].isoformat(), date.fromisoformat(day))
                if share > 0.004 and age < keep_days:
                    log.info("%s: kept %s (bought %d trading days ago; selling costs %.1f%%)", m, o.ticker, age, share * 100)
                    continue
            out.append(o)
        return out

    @staticmethod
    def fresh(state: MarketState, t: str, live: float) -> bool:
        """A live price is believed only if the fund has real closes in the last 3 sessions and is within 6% of them."""
        c = state.panel["close"].get(t)
        if c is None or len(c) < 5:
            return False
        recent = c.iloc[-3:].dropna()
        return len(recent) > 0 and abs(live / float(recent.iloc[-1]) - 1) < 0.06

    def job_sweep(self, m: str) -> list:
        """Put idle cash into the market's own funds. Buying costs about 0.2% and no sale fee, so money that would
        wait for the next yearly rebalance (or was just added) starts working. Never sells anything."""
        from .data.lots import lots_for
        from .pipeline import funds_of
        from .strategy.portfolio import sweep_orders
        mc, b, day = self.cfg.market(m), self.broker(m), self.today(m).isoformat()
        self.store.kv_set(f"last_sweep:{m}", day)
        funds, small = funds_of(self.cfg, m), float(mc.get("sweep_min", 0) or 0)
        if not funds or not small or b.cash() < small:
            return []
        held = b.positions()
        state = self._state(m)
        last = state.panel["close"].iloc[-1].dropna().to_dict()
        live = {t: p for t, p in self.pipe.provider.latest_prices(sorted(set(funds) | set(held))).items() if p and p > 0}
        prices = {**last, **live}
        funds = {t: w for t, w in funds.items() if t in live and self.fresh(state, t, live[t])}
        if not funds:
            log.info("%s: no trustworthy live price for its funds, idle cash waits", m)
            return []
        equity, cash = b.equity(prices), b.cash()
        cap = float(market_param(self.cfg, m, "max_position_pct", "risk", 0.15))
        frac, lots = bool(mc.get("allow_fractional", False)), lots_for(self.cfg, m)
        orders = sweep_orders(funds, equity, cash, prices, held, lots, frac, cap, small,
                              1 - float(self.cfg.get("risk.max_gross_exposure", 0.95)))
        dec = self.risk.check_orders(m, orders, equity, cash, held, last, (pd.Timestamp(day) - state.dates[-1]).days, day,
                                     float(mc.get("cost_bps_per_side", 10)), frac, max_position_pct=cap, lots=lots)
        done = []
        for o in dec.approved:
            cid = f"FF-{m}-{day}-{o.ticker}-BUY-SWEEP"
            if o.qty * o.ref_price < small * 0.9 or self.store.order_exists(cid):
                continue
            r = b.place(o.ticker, "BUY", o.qty, prices[o.ticker], cid)
            self.store.record_order(m, o.ticker, "BUY", o.qty, r.avg_price or prices[o.ticker], r.status, "idle cash", self.mode, r.broker_id, cid)
            done.append(o)
        if done:
            self.notifier.send(f"{m}: idle cash put to work: " + ", ".join(f"{o.qty:g} {o.ticker}" for o in done))
        return done

    def job_rebalance(self, m: str, flatten: bool = False, state: MarketState | None = None,
                      force: bool = False) -> dict:
        mc = self.cfg.market(m)
        state = state or self._state(m)
        b = self.broker(m)
        day = self.today(m).isoformat()
        held_q = b.positions()
        d = state.dates[-1]
        data_age = (pd.Timestamp(day) - d).days
        banned: set = set()
        if flatten:
            targets, table = {}, pd.DataFrame()
        else:
            from .pipeline import strategy_cfg
            mdl = None if strategy_cfg(self.cfg, m).get("pattern") else self.get_model(m, state)
            d, scores = self.scores_now(m, state, mdl)
            est_equity = b.equity(state.panel["close"].iloc[-1].dropna().to_dict())
            targets, table, banned = compute_targets(state, d, scores, set(held_q), self.cfg, equity=est_equity)
            for t in list(targets):   # sold on a news shock recently -> no re-buy yet
                until = self.store.kv_get(f"shock_block:{m}:{t}")
                if until and until >= day and held_q.get(t, 0) <= 0:
                    targets.pop(t, None)
            from .data.universe import get_universe
            names = get_universe(self.cfg.market(m)["universe"])
            from .pipeline import funds_of
            for t in [x for x in targets if held_q.get(x, 0) <= 0 and x not in funds_of(self.cfg, m)]:   # check today's news
                why = self.confirmed_bad_news(m, t, names.get(t, t))
                if why:
                    targets.pop(t, None)
                    self.store.alert("INFO", f"skipped buying {t}: fresh bad news {why}", m)
                    log.info("skipped buying %s %s: fresh bad news %s", m, t, why)
        tickers = sorted(set(targets) | set(held_q))
        prices = b.quotes(tickers) if tickers else {}
        if len(prices) < len(tickers):
            try:
                live_px = self.pipe.provider.latest_prices([t for t in tickers if t not in prices])
                prices.update({k: v for k, v in live_px.items() if v and v > 0})
            except Exception as e:
                log.warning("latest price fetch failed: %s", e)
        last_close = state.panel["close"].iloc[-1].dropna().to_dict()
        for t in tickers:
            prices.setdefault(t, last_close.get(t))
        prices = {t: p for t, p in prices.items() if p and np.isfinite(p)}
        equity, cash = b.equity(prices), b.cash()
        if not flatten:
            self.risk.intraday_check(m, equity, day)
        from .data.lots import lots_for
        orders = targets_to_orders(targets, equity, prices, held_q, lots_for(self.cfg, m),
                                   float(self.cfg.get("strategy.rebalance_band", 0.03)),
                                   bool(mc.get("allow_fractional", False)),
                                   float(market_param(self.cfg, m, "max_position_pct", "risk", 0.15)))
        if not flatten:
            orders = self.drop_wasteful_sells(m, orders, day, set(banned))
        # optional LLM veto on NEW buys only
        vetoed = []
        if self.cfg.get("llm_review.enabled", False) and self.llm.available and not flatten:
            since = (pd.Timestamp(day) - pd.Timedelta(days=7)).tz_localize("UTC").isoformat()
            news = self.store.news_df(m, since)
            keep = []
            for o in orders:
                if o.side == "BUY" and held_q.get(o.ticker, 0) == 0:
                    heads = news[news["ticker"] == o.ticker].sort_values("published", ascending=False)["title"].tolist()
                    res = self.llm.review(o.ticker, state.names.get(o.ticker, o.ticker), m, heads, day)
                    if res["veto"]:
                        vetoed.append((o, res["reason"]))
                        continue
                keep.append(o)
            orders = keep
        decision = self.risk.check_orders(m, orders, equity, cash, held_q, last_close, data_age, day,
                                          float(mc.get("cost_bps_per_side", 10)),
                                          bool(mc.get("allow_fractional", False)),
                                          max_position_pct=float(market_param(self.cfg, m, "max_position_pct", "risk", 0.15)),
                                          lots=lots_for(self.cfg, m))
        ts = f"{day}T12:00:00+00:00" if self.sim_date else None
        placed = []
        for o in decision.approved:
            cid = f"FF-{m}-{day}-{o.ticker}-{o.side}"
            if self.store.order_exists(cid) and not force:
                continue  # idempotent: never send the same order twice in a day
            res = b.place(o.ticker, o.side, o.qty, prices.get(o.ticker, o.ref_price), cid)
            px = res.avg_price or prices.get(o.ticker, o.ref_price)
            self.store.record_order(m, o.ticker, o.side, o.qty, px, res.status,
                                    (o.reason + (" | " + res.message if res.message else "")).strip(" |"),
                                    self.mode, res.broker_id, cid, ts=ts)
            placed.append((o, res))
        for o, why in decision.rejected:
            self.store.record_order(m, o.ticker, o.side, o.qty, o.ref_price, "rejected", why, self.mode,
                                    client_id=f"FF-{m}-{day}-{o.ticker}-{o.side}-rej-{time.time_ns()}", ts=ts)
        for o, why in vetoed:
            self.store.record_order(m, o.ticker, o.side, o.qty, o.ref_price, "vetoed", "LLM: " + why, self.mode,
                                    client_id=f"FF-{m}-{day}-{o.ticker}-{o.side}-veto-{time.time_ns()}", ts=ts)
        if not table.empty:
            self.store.save_signals(m, str(d.date()), table)
        self.store.kv_set(f"last_rebalance:{m}", day)
        from .pipeline import funds_of
        if funds_of(self.cfg, m) and not flatten:      # funds are bought once and kept: a failed buy must be retried
            now_q, lots = b.positions(), lots_for(self.cfg, m)
            left = [t for t, w in targets.items() if now_q.get(t, 0) <= 0 and prices.get(t)
                    and w * equity >= prices[t] * (1e-4 if mc.get("allow_fractional") else lots[t])]
            self.store.kv_set(f"retry_funds:{m}", left)
        summary = (f"{'🔻 FLATTEN' if flatten else '🔁 Rebalance'} {m} ({self.mode}) — equity {equity:,.0f}\n"
                   + "\n".join(f"{o.side} {o.qty:g} {o.ticker} @ ~{prices.get(o.ticker, 0):,.2f} [{r.status}]"
                               for o, r in placed)
                   + (f"\nrejected: {len(decision.rejected)}" if decision.rejected else "")
                   + (f"\nLLM vetoed: {', '.join(o.ticker for o, _ in vetoed)}" if vetoed else "")
                   + ("\n" + "; ".join(decision.notes) if decision.notes else ""))
        self.notifier.send(summary)
        log.info(summary.replace("\n", " | "))
        return {"placed": placed, "rejected": decision.rejected, "vetoed": vetoed, "targets": targets,
                "equity": equity, "table": table}

    def job_retrain(self) -> None:
        for m in self.markets:
            try:
                self.get_model(m, self._state(m), force=True)
            except Exception as e:
                self._job_failed(f"retrain {m}", e)

    def write_report(self) -> None:
        try:
            live_report(self.store, self.cfg, self.cfg.resolve(self.cfg.get("report_path", "reports/latest.html")))
        except Exception as e:
            log.warning("report failed: %s", e)

    # ------------------------------------------------------------------ live gate
    def live_gate(self) -> tuple[bool, str]:
        g = self.cfg.get("live_gate", {})
        lines, ok = [], True
        for m in self.cfg.enabled_markets():
            eq = self.store.query_df("SELECT * FROM equity WHERE market=? AND mode='paper' ORDER BY ts", (m,))
            n_reb = self.store.query_df(
                "SELECT COUNT(DISTINCT substr(ts,1,10)) AS n FROM orders WHERE market=? AND mode='paper' "
                "AND status IN ('filled','submitted')", (m,))["n"].iloc[0]
            if eq.empty:
                lines.append(f"{m}: no paper history yet  ✗")
                ok = False
                continue
            ts = pd.to_datetime(eq["ts"])
            days = (ts.iloc[-1] - ts.iloc[0]).days
            e = eq["equity"]
            ret = e.iloc[-1] / e.iloc[0] - 1
            b = eq["benchmark"].dropna()
            bret = (b.iloc[-1] / b.iloc[0] - 1) if len(b) > 1 else float("nan")
            dd = float((e / e.cummax() - 1).min())
            checks = [
                (days >= g.get("min_paper_trading_days", 60), f"{days} paper days (need {g.get('min_paper_trading_days', 60)})"),
                (n_reb >= g.get("min_paper_rebalances", 10), f"{n_reb} rebalances (need {g.get('min_paper_rebalances', 10)})"),
                ((not g.get("require_beat_benchmark", True)) or (not math.isnan(bret) and ret > bret),
                 f"return {ret:.1%} vs benchmark {bret:.1%}"),
                (abs(dd) <= g.get("max_paper_drawdown_pct", 0.15), f"max drawdown {dd:.1%}"),
            ]
            for passed, text in checks:
                lines.append(f"{m}: {text}  {'✓' if passed else '✗'}")
                ok &= bool(passed)
        return ok, "\n".join(lines)

    # ------------------------------------------------------------------ scheduler
    def _trading_days_since(self, m: str, last: str | None, today: date) -> int:
        if not last:
            return 10 ** 6
        mk = self.markets[m]
        d, n = date.fromisoformat(last), 0
        while d < today:
            d += timedelta(days=1)
            if mk.is_trading_day(d):
                n += 1
        return n

    def due_jobs(self, now_utc: datetime | None = None) -> list[tuple[str, callable]]:
        now_utc = now_utc or datetime.now(timezone.utc)
        jobs = []
        last_news = self.store.kv_get("last_news")
        interval = float(self.cfg.get("news.interval_minutes", 60))
        if self.cfg.get("news.enabled", True) and (
                not last_news or (now_utc - datetime.fromisoformat(last_news)).total_seconds() >= interval * 60):
            jobs.append(("news", self.job_news))
        sc = self.cfg.get("news.shock_watch", {}) or {}
        if sc.get("enabled", True):
            last_shock = self.store.kv_get("last_shock")
            if not last_shock or (now_utc - datetime.fromisoformat(last_shock)).total_seconds() >= \
                    float(sc.get("interval_minutes", 3)) * 60:
                jobs.append(("shock", self.job_shock))
        for m, mk in self.markets.items():
            every = int(market_param(self.cfg, m, "rebalance_every_days", "strategy", 5))
            local = now_utc.astimezone(mk.tz)
            today = local.date()
            if not mk.is_trading_day(today):
                continue
            close_plus = mk.local_dt(today, mk.close) + timedelta(minutes=mk.final_after)
            waited = self.store.kv_get(f"daily_wait:{m}")
            soon = waited and (now_utc - datetime.fromisoformat(waited)).total_seconds() < 300
            if local >= close_plus and self.store.kv_get(f"last_daily:{m}") != today.isoformat() and not soon:
                def _daily(m=m, t=today):
                    out = self.job_daily(m)
                    if not (out or {}).get("waiting"):
                        self.store.kv_set(f"last_daily:{m}", t.isoformat())
                    return out
                jobs.append((f"daily:{m}", _daily))
            reb_at = mk.local_dt(today, mk.rebalance_time)
            last_reb = self.store.kv_get(f"last_rebalance:{m}")
            # one extra rebalance after a fix: set markets.<M>.force_rebalance_id to a new value
            force_id = str(self.cfg.market(m).get("force_rebalance_id") or "")
            force_from = str(self.cfg.market(m).get("force_rebalance_from") or "")      # not before this day
            forced = (bool(force_id) and self.store.kv_get(f"forced_rebalance:{m}") != force_id
                      and today.isoformat() >= force_from)
            forced = forced or (bool(self.store.kv_get(f"retry_funds:{m}")) and last_reb != today.isoformat())
            if reb_at <= local < mk.local_dt(today, mk.close) and (forced or (
                    last_reb != today.isoformat() and self._trading_days_since(m, last_reb, today) >= every)):
                def _reb(m=m, fid=force_id, f=forced):
                    if f:
                        self.store.kv_set(f"forced_rebalance:{m}", fid)
                    return self.job_rebalance(m)
                jobs.append((f"rebalance:{m}", _reb))
            if (self.cfg.market(m).get("sweep_min") and self.store.kv_get(f"last_sweep:{m}") != today.isoformat()
                    and reb_at + timedelta(minutes=5) <= local < mk.local_dt(today, mk.close) - timedelta(minutes=20)):
                jobs.append((f"sweep:{m}", lambda m=m: self.job_sweep(m)))
        week = now_utc.strftime("%G-W%V")
        if now_utc.weekday() == 5 and self.store.kv_get("last_retrain") != week:
            jobs.append(("retrain", lambda w=week: (self.job_retrain(), self.store.kv_set("last_retrain", w))))
        return jobs

    def _job_failed(self, name: str, e: Exception) -> None:
        tb = traceback.format_exc(limit=6)
        log.error("job %s failed: %s\n%s", name, e, tb)
        self.store.alert("ERROR", f"{name}: {e}")
        self.notifier.send(f"❗ FundForge job '{name}' failed: {e}", dedupe_minutes=120)

    def run_once(self) -> list[str]:
        import threading

        ran = []
        now = datetime.now(timezone.utc)
        for name, fn in self.due_jobs():
            if self._stop:
                break
            backoff = self.store.kv_get(f"backoff:{name}")
            if backoff and datetime.fromisoformat(backoff) > now:
                continue
            if name == "shock":         # fast news watch on holdings -> its own thread
                if getattr(self, "_shock_thread", None) is None or not self._shock_thread.is_alive():
                    self._shock_thread = threading.Thread(target=self._safe, args=(name, fn), daemon=True)
                    self._shock_thread.start()
                    ran.append(name)
                continue
            if name == "news":          # slow network job -> background thread
                if self._news_thread is None or not self._news_thread.is_alive():
                    self._news_thread = threading.Thread(target=self._safe, args=(name, fn), daemon=True)
                    self._news_thread.start()
                    ran.append(name)
                continue
            if self._safe(name, fn):
                ran.append(name)
        self.store.kv_set("heartbeat", utcnow())
        return ran

    def _safe(self, name: str, fn) -> bool:
        try:
            log.info("running job %s", name)
            fn()
            return True
        except Exception as e:
            self._job_failed(name, e)
            retry = datetime.now(timezone.utc) + timedelta(minutes=15)
            self.store.kv_set(f"backoff:{name}", retry.isoformat())
            return False

    def run_forever(self, poll_seconds: int = 30) -> None:
        def _sig(*_):
            log.warning("shutdown requested")
            self._stop = True
        signal.signal(signal.SIGINT, _sig)
        signal.signal(signal.SIGTERM, _sig)
        self.notifier.send(f"✅ FundForge started in {self.mode.upper()} mode — markets: {', '.join(self.markets)}")
        while not self._stop:
            self.run_once()
            for _ in range(poll_seconds):
                if self._stop:
                    break
                time.sleep(1)
        self.notifier.send("⏹ FundForge stopped")
