"""Core safety tests. Run: python -m pytest -q"""
from __future__ import annotations

import json
from datetime import date, datetime, timezone

import numpy as np
import pandas as pd
import pytest

from fundforge.config import Config
from fundforge.data.prices import ReplayProvider, SyntheticProvider, to_panel
from fundforge.execution.paper import PaperBroker
from fundforge.features.sentiment import LexiconSentiment, promo_score
from fundforge.features.technical import compute_features
from fundforge.models.ranker import CrossSectionalRanker, make_labels
from fundforge.risk.manager import RiskManager
from fundforge.storage import Store
from fundforge.strategy.portfolio import PlannedOrder, affordable, select_and_weight, targets_to_orders
from fundforge.surveillance.manipulation import manipulation_scores

TICKERS = [f"T{i:02d}.NS" for i in range(30)]


@pytest.fixture(scope="module")
def synth():
    prov = SyntheticProvider(seed=3, years=3, end=date(2026, 6, 30), n_pumps=4)
    hist = prov.history(TICKERS, date(2023, 1, 1), date(2026, 6, 30))
    return prov, hist, to_panel({t: hist[t] for t in TICKERS})


@pytest.fixture()
def store(tmp_path):
    return Store(tmp_path / "t.db")


RISK = {"max_position_pct": 0.15, "max_gross_exposure": 0.95, "daily_loss_halt_pct": 0.03,
        "max_drawdown_kill_pct": 0.15, "max_orders_per_day": 30, "max_order_value_pct": 0.20,
        "price_sanity_pct": 0.06, "stale_data_days": 4, "allow_short": False,
        "exclusions": ["JSWSTEEL.NS"]}


# ----------------------------------------------------------------- look-ahead
def test_features_have_no_lookahead(synth):
    """Features at date t must not change when future data is appended."""
    _, hist, panel = synth
    cut = panel["close"].index[-60]
    trunc = {k: v.loc[:cut] for k, v in panel.items()}
    f_full = compute_features(panel)
    f_trunc = compute_features(trunc)
    for name in f_full:
        a = f_full[name].loc[:cut].iloc[-5:]
        b = f_trunc[name].iloc[-5:]
        pd.testing.assert_frame_equal(a, b, check_exact=False, atol=1e-10, obj=name)


def test_manipulation_scores_no_lookahead(synth):
    _, _, panel = synth
    cut = panel["close"].index[-40]
    s_full, _ = manipulation_scores(panel, None, "NSE")
    s_trunc, _ = manipulation_scores({k: v.loc[:cut] for k, v in panel.items()}, None, "NSE")
    pd.testing.assert_frame_equal(s_full.loc[:cut].iloc[-5:], s_trunc.iloc[-5:], atol=1e-10)


def test_training_is_purged(synth):
    """A model used on date t may only learn from labels fully known by t."""
    _, _, panel = synth
    from fundforge.features.technical import stack_features
    X = stack_features(compute_features(panel))
    y, _ = make_labels(panel["close"], horizon=10)
    m = CrossSectionalRanker({"min_train_rows": 500, "n_estimators": 20, "train_window_days": 400}, horizon=10)
    dates = panel["close"].index
    asof = dates[-50]
    assert m.fit_asof(X, y, asof)
    assert m.trained_until <= dates[dates.get_loc(asof) - 10]


def test_replay_provider_hides_future(synth):
    prov, _, _ = synth
    asof = date(2025, 6, 2)
    rp = ReplayProvider(prov, asof)
    h = rp.history(TICKERS[:3], date(2024, 1, 1), date(2026, 6, 30))
    assert all(df.index.max() <= pd.Timestamp(asof) for df in h.values())


# ----------------------------------------------------------------- surveillance
def test_detects_planted_pumps(synth):
    prov, _, panel = synth
    score, _ = manipulation_scores(panel, None, "NSE")
    caught = 0
    for ev in prov.events:
        if ev["ticker"] in score.columns:
            w = score.loc[ev["start"]:ev["end"], ev["ticker"]]
            caught += int(w.max() >= 0.55)
    assert caught >= max(1, len(prov.events) - 1)
    # and it should not flag the whole market
    assert (score >= 0.55).mean().mean() < 0.01


def test_promo_language():
    assert promo_score("XYZ MULTIBAGGER alert!! target 300% upside, buy now") > 0.7
    assert promo_score("XYZ reports quarterly results in line with estimates") < 0.1
    s = LexiconSentiment().score(["Company beats estimates, profit jumps", "Shares plunge after fraud probe"])
    assert s[0] > 0 > s[1]


# ----------------------------------------------------------------- portfolio
def test_selection_respects_caps_and_bans():
    comb = pd.Series(np.linspace(1, 0, 20), index=[f"S{i}" for i in range(20)])
    vol = pd.Series(0.02, index=comb.index)
    w = select_and_weight(comb, vol, held=set(), banned={"S0"}, top_k=5, max_pos=0.15, gross=0.95)
    assert "S0" not in w and len(w) == 5
    assert max(w.values()) <= 0.15 + 1e-12
    assert sum(w.values()) <= 0.95 + 1e-9


def test_hold_buffer_reduces_churn():
    comb = pd.Series(np.linspace(1, 0, 20), index=[f"S{i}" for i in range(20)])
    vol = pd.Series(0.02, index=comb.index)
    w = select_and_weight(comb, vol, held={"S8"}, banned=set(), top_k=5, hold_buffer=2.0)
    assert "S8" in w            # rank 9 is inside top 10 -> kept
    w2 = select_and_weight(comb, vol, held={"S15"}, banned=set(), top_k=5, hold_buffer=2.0)
    assert "S15" not in w2      # rank 16 is outside -> replaced


def test_affordability_drops_unbuyable():
    t = affordable({"CHEAP": 0.1, "PRICEY": 0.1}, equity=10000, prices={"CHEAP": 50, "PRICEY": 5000},
                   max_pos=0.15)
    assert "PRICEY" not in t and t["CHEAP"] <= 0.15


def test_orders_sell_first_and_skip_small():
    orders = targets_to_orders({"A": 0.10, "B": 0.10}, equity=100000, prices={"A": 100, "B": 100, "C": 100},
                               positions={"C": 50, "B": 99})
    assert orders[0].side == "SELL" and orders[0].ticker == "C"
    assert all(o.ticker != "B" for o in orders)   # 99 -> 100 shares is too small to trade


# ----------------------------------------------------------------- risk
def test_risk_blocks_exclusions_shorts_and_bad_prices(store):
    rm = RiskManager(RISK, store)
    orders = [PlannedOrder("JSWSTEEL.NS", "BUY", 10, 1000), PlannedOrder("X.NS", "SELL", 5, 100),
              PlannedOrder("Y.NS", "BUY", 10, 150), PlannedOrder("Z.NS", "BUY", 10, 100)]
    d = rm.check_orders("NSE", orders, equity=100000, cash=100000, positions={},
                        last_close={"Y.NS": 100, "Z.NS": 100, "JSWSTEEL.NS": 1000, "X.NS": 100},
                        data_age_days=1, day="2026-01-05")
    reasons = {o.ticker: r for o, r in d.rejected}
    assert "exclusion" in reasons["JSWSTEEL.NS"]
    assert "short" in reasons["X.NS"]
    assert "from last close" in reasons["Y.NS"]
    assert [o.ticker for o in d.approved] == ["Z.NS"]


def test_risk_position_and_cash_limits(store):
    rm = RiskManager(RISK, store)
    d = rm.check_orders("NSE", [PlannedOrder("A.NS", "BUY", 190, 100)], equity=100000, cash=100000,
                        positions={}, last_close={"A.NS": 100}, data_age_days=1, day="2026-01-05")
    assert d.approved and d.approved[0].qty * 100 <= 0.15 * 100000 * 1.02
    d2 = rm.check_orders("NSE", [PlannedOrder("A.NS", "BUY", 100, 100)], equity=100000, cash=3000,
                         positions={}, last_close={"A.NS": 100}, data_age_days=1, day="2026-01-05")
    assert not d2.approved  # 5% cash buffer leaves no room


def test_small_account_order_up_to_position_cap(store):
    # Rs 10,000 sleeve, 5 positions at 25% each: a Rs 2,446 buy is above the 20%
    # order cap but within the 25% position cap, so it must go through.
    rm = RiskManager(RISK, store)
    d = rm.check_orders("NSE", [PlannedOrder("A.NS", "BUY", 18, 135.9)], equity=10000, cash=10000,
                        positions={}, last_close={"A.NS": 135.9}, data_age_days=1, day="2026-01-05",
                        max_position_pct=0.25)
    assert d.approved and d.approved[0].qty == 18
    # An order bigger than one position is clipped, not dropped.
    d2 = rm.check_orders("NSE", [PlannedOrder("B.NS", "BUY", 40, 100)], equity=10000, cash=10000,
                         positions={}, last_close={"B.NS": 100}, data_age_days=1, day="2026-01-05",
                         max_position_pct=0.25)
    assert d2.approved and d2.approved[0].qty * 100 <= 2500


def test_kill_switch_and_daily_halt(store):
    rm = RiskManager(RISK, store)
    rm.update_equity("NSE", 100000, "2026-01-05")         # daily job after each close
    assert rm.can_buy("NSE", "2026-01-06")[0]
    rm.update_equity("NSE", 96000, "2026-01-06")          # -4% close to close
    assert not rm.can_buy("NSE", "2026-01-07")[0]         # next session: no new buys
    rm.update_equity("NSE", 96500, "2026-01-07")          # calm day clears the halt
    assert rm.can_buy("NSE", "2026-01-08")[0]
    assert not rm.intraday_check("NSE", 93000, "2026-01-08")   # -3.6% vs last close, live
    assert not rm.can_buy("NSE", "2026-01-08")[0]
    rm.update_equity("NSE", 84000, "2026-01-09")          # -16% from peak
    assert rm.kill_switch_on("NSE")
    d = rm.check_orders("NSE", [PlannedOrder("A.NS", "BUY", 1, 100), PlannedOrder("B.NS", "SELL", 1, 100)],
                        equity=84000, cash=50000, positions={"B.NS": 5}, last_close={"A.NS": 100, "B.NS": 100},
                        data_age_days=1, day="2026-01-07")
    assert [o.side for o in d.approved] == ["SELL"]       # selling still allowed
    rm.resume("NSE")
    assert not rm.kill_switch_on("NSE")


def test_stale_data_blocks_buys(store):
    rm = RiskManager(RISK, store)
    d = rm.check_orders("NSE", [PlannedOrder("A.NS", "BUY", 1, 100)], 100000, 100000, {}, {"A.NS": 100},
                        data_age_days=9, day="2026-01-05")
    assert not d.approved and "stale" in d.rejected[0][1]


# ----------------------------------------------------------------- paper broker
def test_paper_broker_costs_and_no_shorting(store):
    b = PaperBroker("NSE", store, 10000, cost_bps_per_side=10, slippage_bps=5)
    r = b.place("A.NS", "BUY", 10, 100, "c1")
    assert r.ok and b.positions()["A.NS"] == 10
    assert b.cash() < 10000 - 1000                     # paid slippage + costs
    assert not b.place("A.NS", "SELL", 11, 100, "c2").ok
    assert b.place("A.NS", "SELL", 10, 100, "c3").ok
    assert b.cash() < 10000                            # a round trip costs money
    assert "A.NS" not in b.positions()


def test_live_mode_requires_explicit_opt_in(tmp_path, monkeypatch):
    from fundforge.engine import Engine
    cfg = Config.load(overrides={"mode": "live", "db_path": str(tmp_path / "x.db"),
                                 "alerts": {"telegram": False}, "data": {"provider": "synthetic"}})
    monkeypatch.delenv("FUNDFORGE_LIVE", raising=False)
    eng = Engine(cfg)
    ok, why = eng.live_allowed()
    assert not ok and "FUNDFORGE_LIVE" in why
    with pytest.raises(RuntimeError):
        eng.broker("NSE")
    monkeypatch.setenv("FUNDFORGE_LIVE", "I_ACCEPT_THE_RISK")
    ok, why = eng.live_allowed()
    assert not ok and "live gate" in why                 # no paper track record yet


# ----------------------------------------------------------------- news events
def test_event_reader_orders_vs_legal_orders():
    from fundforge.events.classify import classify, parse_amount
    assert classify("The Company has received an order worth INR 6.2 Crore for steel girders").direction == 1
    assert classify("Bags order worth Rs. 1,250 crore from NHAI").kind == "gov_contract"
    assert classify("Receipt of Order from Deputy Commissioner under Section 73 of GST Act") is None
    assert classify("Raytheon awarded $2.1 billion U.S. Navy contract").kind == "gov_contract"
    assert classify("ABC Ltd CEO resigns with immediate effect").direction == -1
    assert parse_amount("order worth Rs. 1,250 crore") == (1250.0, "INR")
    assert parse_amount("$2.1 billion contract") == (2100.0, "USD")


def test_event_study_uses_first_tradable_open():
    import pandas as pd
    from fundforge.events.study import entry_index, measure
    idx = pd.bdate_range("2025-01-01", periods=60)
    px = pd.DataFrame({"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 1e6}, index=idx)
    d = idx[40]
    # stock gaps up 5% the day after news, then drifts +1%/day; index flat
    px.loc[d:, ["open", "close", "high"]] = 105.0
    px.loc[idx[41]:, "close"] = [105 * 1.01 ** (k + 1) for k in range(len(idx) - 41)]
    bench = pd.DataFrame({"open": 100.0, "high": 100.0, "low": 100.0, "close": 100.0, "volume": 1}, index=idx)
    # announced after the close the day before -> first tradable open is day 40 (after the gap)
    ts = idx[39] + pd.Timedelta(hours=18)
    assert entry_index(idx, ts, "US", False) == 40
    ev = pd.DataFrame([{"ticker": "X", "market": "US", "source": "T", "kind": "order_win", "direction": 1,
                        "ts": ts, "headline": "x", "amount_local": None, "date_only": False}])
    res = measure(ev, {"X": px}, {"US": bench})
    assert abs(res.loc[0, "gap_before"] - 0.05) < 1e-9          # the jump we could not catch
    assert res.loc[0, "ar1"] < 0.001                             # day 40: open 105 -> close 105, minus cost
    assert res.loc[0, "ar3"] > 0.015                             # the drift after entry


def test_news_shock_rules(tmp_path, monkeypatch):
    from datetime import datetime, time as dtime, timezone
    from fundforge.engine import Engine
    cfg = Config.load(overrides={"mode": "paper", "db_path": str(tmp_path / "x.db"),
                                 "alerts": {"telegram": False}, "data": {"provider": "synthetic"},
                                 "news": {"shock_watch": {"min_sources": 2, "gap_limit": 0.08}}})
    eng = Engine(cfg)
    b = eng.broker("US")
    for t in ("NVDA", "AMD", "INTC"):
        assert b.place(t, "BUY", 1, 100.0, f"seed-{t}").ok
    now = datetime.now(timezone.utc)
    news = {
        # confirmed by two publishers, price only -6% -> sell
        "NVDA": [{"title": "Nvidia CEO Jensen Huang resigns, effective immediately", "url": "a", "published": now, "source": "Reuters"},
                 {"title": "Jensen Huang resigns as Nvidia CEO effective immediately", "url": "b", "published": now, "source": "CNBC"},
                 {"title": "Nvidia unveils new chip", "url": "c", "published": now, "source": "Verge"}],
        # confirmed, but already -15% at the open and not business damage -> hold
        "AMD": [{"title": "AMD CEO resigns effective immediately", "url": "d", "published": now, "source": "Reuters"},
                {"title": "AMD chief executive resigns with immediate effect", "url": "e", "published": now, "source": "Bloomberg"}],
        # only ONE publisher -> not confirmed -> nothing
        "INTC": [{"title": "Intel CEO resigns effective immediately", "url": "f", "published": now, "source": "SomeBlog"}],
    }
    monkeypatch.setattr(eng.news, "fetch", lambda t, n, m, d=1: news.get(t, []))
    prev = {"NVDA": 170.0, "AMD": 188.0, "INTC": 170.0}
    monkeypatch.setattr(eng, "_prev_close", lambda m, t, today: prev.get(t))
    monkeypatch.setattr(eng.pipe.provider, "latest_prices", lambda ts: {t: 160.0 for t in ts})
    for mk in eng.markets.values():
        mk.open, mk.close = dtime(0, 0), dtime(23, 59); mk.calendar_code = None
        monkeypatch.setattr(mk, "is_trading_day", lambda d: True)
    assert eng.job_shock() == 1
    pos = b.positions()
    assert "NVDA" not in pos and "AMD" in pos and "INTC" in pos
    assert eng.store.kv_get("shock_block:US:NVDA")
    # business damage sells even after a big gap
    news["AMD"] = [{"title": "AMD files for bankruptcy", "url": "g", "published": now, "source": "Reuters"},
                   {"title": "AMD bankruptcy filing shocks market", "url": "h", "published": now, "source": "WSJ"}]
    assert eng.job_shock() == 1 and "AMD" not in b.positions()
    assert eng.job_shock() == 0              # nothing acted on twice


def test_news_model_learns_planted_reaction():
    from fundforge.events.news_model import build_dataset, train_eval
    rng = np.random.default_rng(1)
    idx = pd.bdate_range("2025-01-01", periods=240)
    prices = {"SPY": pd.DataFrame({"open": 100.0, "high": 100.0, "low": 100.0, "close": 100.0, "volume": 1e6}, index=idx)}
    rows = []
    for i in range(30):
        c = 100 * np.cumprod(1 + rng.normal(0, 0.01, len(idx)))
        df = pd.DataFrame({"open": c.copy(), "high": c * 1.01, "low": c * 0.99, "close": c, "volume": 1e6}, index=idx)
        for d in rng.choice(np.arange(30, 230), 20, replace=False):
            good = rng.random() < 0.5
            rows.append({"ticker": f"T{i}", "market": "US", "title": "wins government contract" if good else "CEO resigns",
                         "ts": (idx[d] - pd.Timedelta(hours=4)).tz_localize("America/New_York").tz_convert("UTC")})
            df.iloc[d, 3] = df.iloc[d, 0] * (1.015 if good else 0.985)
        prices[f"T{i}"] = df
    ds = build_dataset(pd.DataFrame(rows), prices)
    out, _ = train_eval(ds)
    assert out["results"]["ar1"]["test_ic"] > 0.3 and out["pass"]


def test_event_trader_records_news_and_trades_only_with_a_passed_model(tmp_path, monkeypatch):
    from datetime import datetime, timezone, time as dtime
    from fundforge.events import live_news
    from fundforge.events.live import EventTrader
    cfg = Config.load("config/paper_3day.yaml", overrides={
        "db_path": str(tmp_path / "m.db"), "report_path": str(tmp_path / "r" / "x.html"),
        "data": {"cache_dir": str(tmp_path / "cache"), "provider": "synthetic"},
        "events": {"db_path": str(tmp_path / "ev.db"), "unproven_until": "2999-01-01"}})
    cfg.set("events.markets.NSE.enabled", True)
    tr = EventTrader(cfg)
    now = datetime.now(timezone.utc)
    heads = [{"ts": now, "title": "Titagarh Rail bags Rs 1,800 crore order from Indian Railways", "url": "u1",
              "source": "et", "ticker": "TITAGARH.NS", "market": "NSE"}]
    monkeypatch.setattr(live_news, "india_headlines", lambda matcher: heads)
    monkeypatch.setattr(live_news, "google_headlines", lambda names, m, hours=6, pause=2.0: [])
    monkeypatch.setattr(EventTrader, "matcher", lambda self: None)
    idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=60)
    df = pd.DataFrame({"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 5e6}, index=idx)
    monkeypatch.setattr(tr.prov, "history", lambda ts, start, end=None: {t: df for t in ts})
    monkeypatch.setattr(tr.prov, "latest_prices", lambda ts: {t: 100.0 for t in ts})
    for mk in tr.markets.values():
        mk.open, mk.close = dtime(0, 0), dtime(23, 59); mk.calendar_code = None
        monkeypatch.setattr(mk, "is_trading_day", lambda d: True)
    assert tr.fetch_new("NSE") == []                 # first run: existing headlines are old news
    heads[0] = dict(heads[0], url="u2")
    tr.step()                                        # no passed model -> record only, no trade
    assert tr.store.query_df("SELECT COUNT(*) n FROM news_live")["n"].iloc[0] >= 2
    assert "TITAGARH.NS" not in tr.brokers["NSE"].positions()   # idle money may wait in the index fund
    monkeypatch.setattr(EventTrader, "predict", lambda self, m, t, titles: (0.01, 0.03))
    heads[0] = dict(heads[0], url="u3", title="Titagarh Rail wins another big order")
    tr.step()
    assert "TITAGARH.NS" in tr.brokers["NSE"].positions()


def test_spike_block_and_sector_cap():
    from types import SimpleNamespace
    from fundforge.pipeline import spike_flags
    idx = pd.bdate_range("2025-01-01", periods=40)
    base = pd.DataFrame(100.0, index=idx, columns=["A", "B"])
    vol = pd.DataFrame(1e6, index=idx, columns=["A", "B"])
    close = base.copy(); close.iloc[-1, 0] = 112.0          # A jumps 12% today
    P = {"close": close, "open": base.copy(), "high": close.copy(), "low": base.copy(), "volume": vol}
    st = SimpleNamespace(panel=P)
    assert spike_flags(st, idx[-1], ["A", "B"]) == {"A"}
    combined = pd.Series({"HDFCBANK.NS": 0.9, "ICICIBANK.NS": 0.8, "SBIN.NS": 0.7, "TCS.NS": 0.6})
    from fundforge.data.universe import SECTORS
    w = select_and_weight(combined, pd.Series(0.02, index=combined.index), held=set(), banned=set(), top_k=3,
                          sectors=SECTORS, max_per_sector=2)
    assert set(w) == {"HDFCBANK.NS", "ICICIBANK.NS", "TCS.NS"}      # third bank skipped


def test_day_only_google_news_never_trades_before_the_news_existed():
    """Google News gives only the day (midnight US Pacific). The model must count each
    headline from the END of that day, so a trade can never sit before the news."""
    from fundforge.events.news_model import build_dataset, safe_time
    idx = pd.bdate_range("2025-01-01", periods=80)
    flat = pd.DataFrame({"open": 100.0, "high": 100.0, "low": 100.0, "close": 100.0, "volume": 1e6}, index=idx)
    prices = {"SPY": flat, "^NSEI": flat, "AAA": flat.copy(), "BBB.NS": flat.copy()}
    d = idx[40]                                     # a Tuesday-ish trading day
    stamp = pd.Timestamp(d.date()).tz_localize("America/Los_Angeles").tz_convert("UTC")  # 08:00 GMT
    news = pd.DataFrame([
        {"ticker": "AAA", "market": "US", "ts": stamp, "title": "AAA wins contract", "source": "google_news"},
        {"ticker": "BBB.NS", "market": "NSE", "ts": stamp, "title": "BBB wins order", "source": "google_news"},
        {"ticker": "AAA", "market": "US", "ts": stamp + pd.Timedelta(minutes=17), "title": "AAA live", "source": "live"}])
    st = safe_time(news)
    assert st[0] == stamp + pd.Timedelta(days=1) and st[2] == news.ts[2]   # live times are kept as they are
    ds = build_dataset(news, prices).set_index(["ticker", "text"])
    # US: news from any time on day d (US Pacific) -> first trade at the open of the next day, never day d
    assert ds.loc[("AAA", "AAA wins contract"), "date"] == idx[41]
    # India: day d ends 12:30/13:30 IST on d+1, after the open -> first trade on d+2
    assert ds.loc[("BBB.NS", "BBB wins order"), "date"] == idx[42]


def test_panic_dip_buyer_buys_a_crash_but_not_a_fraud(tmp_path, monkeypatch):
    from datetime import time as dtime
    from fundforge.events.live import EventTrader
    cfg = Config.load("config/paper_3day.yaml", overrides={
        "db_path": str(tmp_path / "m.db"), "report_path": str(tmp_path / "r" / "x.html"),
        "data": {"cache_dir": str(tmp_path / "cache"), "provider": "synthetic"},
        "events": {"db_path": str(tmp_path / "ev.db")}})
    cfg.set("events.markets.NSE.enabled", True)
    tr = EventTrader(cfg)
    idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=30)
    flat = pd.DataFrame({"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 5e6}, index=idx)
    crash = flat.copy()
    crash.loc[idx[-5]:, ["open", "close"]] = 78.0          # -22% over the last finished days
    crash.loc[idx[-1], ["open", "close"]] = 79.0            # today's bar (not finished) is ignored
    hist = {"TCS.NS": crash, "INFY.NS": crash.copy()}
    monkeypatch.setattr(tr.prov, "history", lambda ts, start, end=None: {t: hist.get(t, flat) for t in ts})
    monkeypatch.setattr(tr.prov, "latest_prices", lambda ts: {t: 79.0 if t in hist else 100.0 for t in ts})
    mk = tr.markets["NSE"]
    mk.open, mk.close = dtime(0, 0), dtime(23, 59)
    monkeypatch.setattr(mk, "is_trading_day", lambda d: True)
    tr.store.execute("INSERT INTO news_live (ticker, market, ts, title, url, source, kind, direction) VALUES "
                     "('INFY.NS','NSE',?, 'Infosys accounting fraud probe','x','et','fraud_default',-1)",
                     (pd.Timestamp.utcnow().isoformat(),))
    tr.dip_step("NSE")
    pos = tr.brokers["NSE"].positions()
    assert "TCS.NS" in pos and "INFY.NS" not in pos
    assert tr._kv("held:NSE")["TCS.NS"]["hold"] == 5
    tr.dip_step("NSE")                                        # once a day only
    assert len(tr.brokers["NSE"].positions()) == 1


def test_each_market_can_have_its_own_model_settings():
    from fundforge.pipeline import strategy_cfg
    cfg = Config.load("config/paper_3day.yaml")
    cfg.set("markets.HK.strategy", {"horizon_days": 5, "model": {"num_leaves": 7}})
    hk, us = strategy_cfg(cfg, "HK"), strategy_cfg(cfg, "US")
    assert hk["horizon_days"] == 5 and hk["model"]["num_leaves"] == 7
    assert hk["model"]["n_estimators"] == us["model"]["n_estimators"]      # the rest is kept
    assert us["horizon_days"] == cfg.get("strategy.horizon_days") and us["model"]["num_leaves"] == 15


def test_model_lab_rule_needs_a_clear_win():
    from fundforge.backtest.model_lab import winners
    base = {"market": "US", "variant": "current", "dsr": 0.30, "ic": 0.010, "maxdd": -0.20}
    rows = [base, dict(base, variant="a", dsr=0.38, ic=0.02),            # not 0.10 better
            dict(base, variant="b", dsr=0.45, ic=0.005),                   # IC worse
            dict(base, variant="c", dsr=0.50, ic=0.02, maxdd=-0.30),       # falls 10 points deeper
            dict(base, variant="d", dsr=0.45, ic=0.02, maxdd=-0.22)]
    assert winners(rows) == {"US": "d"}
    assert winners(rows[:3]) == {"US": "current"}


def test_unproven_model_only_acts_on_real_news_about_the_company(tmp_path):
    from fundforge.events.live import EventTrader
    cfg = Config.load("config/paper_3day.yaml", overrides={
        "db_path": str(tmp_path / "m.db"), "report_path": str(tmp_path / "r" / "x.html"),
        "data": {"cache_dir": str(tmp_path / "cache"), "provider": "synthetic"},
        "events": {"db_path": str(tmp_path / "ev.db"), "unproven_until": "2999-01-01"}})
    cfg.set("events.markets.NSE.enabled", True)
    tr = EventTrader(cfg)
    tr._model = {"pass": False}
    ok = lambda m, t, kind, d, h: tr.unproven_ok(m, {"ticker": t, "kind": kind, "direction": d, "headline": h})[0]
    assert not ok("US", "TSLA", "news", 0, "Belgrade Nikola Tesla (BEG) live arrivals")          # no event
    assert not ok("US", "LLY", "approval", 1, "Novo Nordisk wins FDA approval for new weight-loss shot")  # a rival
    assert ok("US", "LLY", "approval", 1, "Eli Lilly wins FDA approval for new drug")
    assert not ok("US", "MSFT", "legal_trouble", -1, "Publishers sue Microsoft")                   # bad news
    assert ok("US", "XOM", "panic_dip", 1, "fell 18% vs the index")
    # the company must be the subject, not a bank or shop mentioned in someone else's news
    assert not ok("US", "GS", "upgrade", 1, "Carnival stock price target raised to $40 by Goldman Sachs on strong results")
    assert not ok("US", "WMT", "partnership", 1, "SellCord Partners with Vibe.co to Bring Connected TV Advertising to Walmart Brands")
    assert ok("US", "NVDA", "mgmt_return", 1, "NVIDIA founder Jensen Huang returns as CEO")
    # a look back or a question is not fresh news (both were really bought on 21 Dec and lost money)
    assert not ok("US", "NVDA", "mgmt_return", 1, "NVIDIA Stock Price Rises 12.50% Since Jensen Huang's Return as CEO, After the Initial 31.5% Rally")
    assert not ok("US", "AVGO", "results_good", 1, "[unproven model +1.5%/3d] Is Broadcom (NASDAQ:AVGO) Backing Its 11% Dividend Increase With USD 106.5 Billion of Record Revenue?")
    assert ok("US", "GE", "gov_contract", 1, "GE Aerospace (GE) Wins $9.54M U.S. Navy Engine Order - GuruFocus")
    assert ok("US", "AMD", "contract", 1, "Pentagon picks chip maker (NASDAQ: AMD) for new deal")
    tr._model = {"pass": True}
    assert ok("US", "TSLA", "news", 0, "anything")              # a model that passed is trusted as is
    cfg.set("events.unproven_until", "2000-01-01")                 # the date has passed: record only
    cfg.set("events.markets.NSE.enabled", True)
    tr2 = EventTrader(cfg); tr2._model = {"pass": False}
    r = tr2.unproven_ok("US", {"ticker": "LLY", "kind": "approval", "direction": 1, "headline": "Eli Lilly wins FDA approval for new drug"})
    assert not r[0] and "recording only" in r[1]
    assert tr2.unproven_ok("US", {"ticker": "XOM", "kind": "panic_dip", "direction": 1, "headline": "fell 18%"})[0]


def test_small_account_skips_stocks_it_cannot_afford_and_takes_the_next_best():
    from fundforge.pipeline import Pipeline, compute_targets
    cfg = Config.load("config/paper_3day.yaml", overrides={"data": {"provider": "synthetic"}})
    cfg.set("markets.NSE.universe", "nse_large")
    _pick_stocks(cfg)                                          # this test is about affordability only
    pipe = Pipeline(cfg)
    st = pipe.build("NSE")
    d = st.panel["close"].index[-1]
    elig = [t for t in st.panel["close"].columns if bool(st.eligible.loc[d].get(t, False))][:12]
    scores = pd.Series(np.linspace(1, 0, len(elig)), index=elig)
    st.panel["close"].loc[d, elig[:3]] = 9_000.0            # the 3 best ideas cost Rs 9,000 a share
    st.panel["close"].loc[d, elig[3:]] = 500.0
    st.exposure.loc[d] = 1.0                                   # market regime: fully invested
    targets, table, _ = compute_targets(st, d, scores, set(), cfg, equity=10_000)
    assert not set(targets) & set(elig[:3])                   # can't buy one share inside a 25% slot
    assert len(targets) >= 4 and set(targets) <= set(elig[3:])    # the next-best affordable ones instead
    assert "position slot" in table.loc[elig[0], "flags"]


def test_forced_rebalance_runs_once_per_id(tmp_path):
    from datetime import datetime as _dt, timezone as _tz
    from fundforge.engine import Engine
    cfg = Config.load("config/paper_3day.yaml", overrides={
        "db_path": str(tmp_path / "m.db"), "report_path": str(tmp_path / "r" / "x.html"),
        "data": {"cache_dir": str(tmp_path / "cache"), "provider": "synthetic"}})
    cfg.set("markets.NSE.force_rebalance_id", "fix-1")
    cfg.set("markets.NSE.force_rebalance_from", "2026-12-21")
    eng = Engine(cfg)
    mk = eng.markets["NSE"]
    day = pd.Timestamp("2026-12-21").date()
    now = mk.local_dt(day, mk.rebalance_time).astimezone(_tz.utc) + pd.Timedelta(minutes=30)
    eng.store.kv_set("last_rebalance:NSE", day.isoformat())          # already rebalanced today
    names = [n for n, _ in eng.due_jobs(now)]
    assert "rebalance:NSE" in names
    cfg.set("markets.NSE.force_rebalance_from", "2026-12-22")        # planned for a later day: not yet
    assert "rebalance:NSE" not in [n for n, _ in eng.due_jobs(now)]
    cfg.set("markets.NSE.force_rebalance_from", "2026-12-21")
    eng.store.kv_set("forced_rebalance:NSE", "fix-1")
    assert "rebalance:NSE" not in [n for n, _ in eng.due_jobs(now)]


def test_no_buy_into_fresh_confirmed_bad_news(tmp_path, monkeypatch):
    from datetime import datetime as _dt, timezone as _tz
    from fundforge.engine import Engine
    cfg = Config.load("config/paper_3day.yaml", overrides={
        "db_path": str(tmp_path / "m.db"), "report_path": str(tmp_path / "r" / "x.html"),
        "data": {"cache_dir": str(tmp_path / "cache"), "provider": "synthetic"}})
    eng = Engine(cfg)
    now = _dt.now(_tz.utc)
    bad = [{"title": "XYZ Bank hit by Rs 92 crore fraud, shares slide", "source": s, "url": "", "published": now}
           for s in ("moneycontrol", "economic times")]
    monkeypatch.setattr(eng.news, "fetch", lambda t, n, m, d: bad if t == "BAD.NS" else
                        [{"title": "XYZ wins order", "source": "et", "url": "", "published": now}])
    assert eng.confirmed_bad_news("NSE", "BAD.NS", "XYZ Bank")
    assert eng.confirmed_bad_news("NSE", "OK.NS", "XYZ") is None
    monkeypatch.setattr(eng.news, "fetch", lambda t, n, m, d: bad[:1])          # one source only: not confirmed
    assert eng.confirmed_bad_news("NSE", "BAD.NS", "XYZ Bank") is None


def test_day_one_report_compares_with_the_index(tmp_path):
    import types
    from fundforge.daily_report import market_summary
    from fundforge.storage import Store
    cfg = Config.load("config/paper_3day.yaml")
    st = Store(str(tmp_path / "s.db"))
    st.record_equity("NSE", 9970.0, 6066.0, 26000.0, "paper", ts="2026-12-21T15:40:00")
    bench = pd.Series([25800.0, 26000.0], index=pd.to_datetime(["2026-12-18", "2026-12-21"]))
    fake = types.SimpleNamespace(bench=bench, panel={"close": pd.DataFrame(index=bench.index)}, names={},
                                 regime=pd.Series(["bull_calm"]), exposure=pd.Series([1.0]))
    out = market_summary(st, cfg, "NSE", fake)
    assert abs(out["bench_day_pct"] - (26000 / 25800 - 1)) < 1e-9
    assert abs(out["bench_total_pct"] - (26000 / 25800 - 1)) < 1e-9


def test_lookahead_check_is_clean_and_catches_a_planted_leak(monkeypatch):
    import fundforge.backtest.bias_check as bc
    cfg = Config.load("config/paper_3day.yaml", overrides={"data": {"provider": "synthetic", "history_years": 3}})
    cfg.set("markets.NSE.universe", "nse_large")
    r = bc.check_market(cfg, "NSE", n_dates=4)
    assert r["dates"] == 4 and r["biased"] == {}, r
    real = bc.compute_features

    def leaky(panel):
        f = real(panel)
        f["tomorrow"] = panel["close"].shift(-1) / panel["close"]     # peeks at the next day
        return f
    monkeypatch.setattr(bc, "compute_features", leaky)
    r = bc.check_market(cfg, "NSE", n_dates=4)
    assert "tomorrow" in r["biased"] and len(r["biased"]) == 1, r


def test_email_is_money_first():
    from fundforge.email_report import render_email, subject_line, total_in_inr
    s = {"market": "NSE", "currency": "INR", "starting_capital": 10000, "equity": 9970.17, "cash": 6066.47,
         "day_pnl": -29.83, "day_pct": -0.00298, "total_pnl": -29.83, "total_pct": -0.00298, "bench_day_pct": -0.0065,
         "positions": [{"ticker": "KOTAKBANK.NS", "name": "Kotak Mahindra Bank Ltd.", "qty": 4, "avg_price": 522.71,
                        "last": 521.75, "pnl_pct": -0.0018}],
         "orders": [{"ticker": "MAHABANK.NS", "side": "SELL", "qty": 18, "price": 88.64, "status": "filled",
                     "reason": "news shock: fraud_default"}]}
    us = {"market": "US", "currency": "USD", "starting_capital": 200, "equity": 210, "cash": 0, "day_pnl": 10,
          "day_pct": 0.05, "total_pnl": 10, "total_pct": 0.05, "bench_day_pct": None, "positions": [], "orders": []}
    h = render_email([s, us], [], "Day 1", {"USD": 92.0})
    assert "₹9,970.17" in h and "−₹29.83" in h and "ahead of the index by 0.35 pts" in h
    assert "Profit by country" in h and "NET PROFIT / LOSS SO FAR" in h
    assert "Kotak Mahindra Bank" in h and "−₹3.84" in h and "news alarm" in h
    assert "<script" not in h and "<style" not in h                     # email clients strip these
    tot = total_in_inr([s, us], {"USD": 92.0})
    assert abs(tot[0] - (9970.17 + 210 * 92)) < 1e-6 and abs(tot[1] - (-29.83 + 920)) < 1e-6
    assert total_in_inr([s, us], {}) is None                            # no rate, no made-up total
    assert subject_line([s, us], "Day 1") == "FundForge Day 1: India −0.30% · United States +5.00%"


def test_news_trader_locks_a_stock_after_two_losses(tmp_path, monkeypatch):
    from datetime import date as _d
    from fundforge.events.live import EventTrader
    cfg = Config.load("config/paper_3day.yaml", overrides={
        "db_path": str(tmp_path / "m.db"), "report_path": str(tmp_path / "r" / "x.html"),
        "data": {"cache_dir": str(tmp_path / "cache"), "provider": "synthetic"},
        "events": {"db_path": str(tmp_path / "ev.db")}})
    cfg.set("events.markets.NSE.enabled", True)
    tr = EventTrader(cfg)
    tr.store.kv_set("losses:US:TSLA", [_d.today().isoformat(), _d.today().isoformat()])
    monkeypatch.setattr(tr, "_price", lambda t: 100.0)
    tr.buy("US", {"ticker": "TSLA", "kind": "order_win", "headline": "Tesla wins order"})
    assert "TSLA" not in tr.brokers["US"].positions()


def test_rupees_use_lakh_grouping():
    from fundforge.email_report import money
    assert money(146260, "INR", dec=0) == "₹1,46,260"
    assert money(-26.77, "INR", sign=True) == "−₹26.77"
    assert money(12345678.9, "INR", dec=2) == "₹1,23,45,678.90"
    assert money(117800, "HKD", dec=0) == "HK$117,800"


def test_pattern_lab_finds_planted_momentum_and_uses_no_future():
    import numpy as np, pandas as pd
    from fundforge.backtest import pattern_lab as pl
    idx = pd.bdate_range("2016-01-01", periods=900)
    rng = np.random.default_rng(1)
    cols = [f"S{i}" for i in range(30)]
    drift = np.linspace(-0.0004, 0.0008, 30)                       # higher number = steadier riser
    r = rng.normal(0, 0.01, (900, 30)) + drift
    close = pd.DataFrame(100 * np.cumprod(1 + r, axis=0), index=idx, columns=cols)
    panel = {"close": close, "open": close.shift(1).fillna(close), "high": close, "low": close,
             "volume": pd.DataFrame(1e6, index=idx, columns=cols)}
    bench = close.mean(axis=1)
    sc = pl.scores(panel, bench)
    elig = pd.DataFrame(True, index=idx, columns=cols)
    port = pl.run_pattern("momentum_12_1", panel, bench, sc, elig, cost=0.001)
    ev = pl.evaluate(port, bench.pct_change().fillna(0), n_trials=1)
    assert ev["excess"] > 0.03                                      # the persistent risers get picked
    # no future: scores up to day 500 are the same when everything after day 500 is wiped
    cut = {k: v.iloc[:501] for k, v in panel.items()}
    sc2 = pl.scores(cut, bench.iloc[:501])
    for k in ("momentum_12_1", "low_volatility", "near_52w_high", "low_max", "momentum_lowvol"):
        a, b = sc[k].iloc[500], sc2[k].iloc[500]
        assert np.allclose(a.fillna(0), b.fillna(0)), k
    assert pl.passes({"half1": 0.02, "half2": 0.01, "dsr_excess": 0.7})
    assert not pl.passes({"half1": 0.02, "half2": -0.01, "dsr_excess": 0.9})


def test_same_month_score_looks_at_next_month():
    import numpy as np, pandas as pd
    from fundforge.backtest import pattern_lab as pl
    idx = pd.bdate_range("2019-01-01", "2023-12-31")
    cols = ["A", "B"]
    close = pd.DataFrame(100.0, index=idx, columns=cols)
    # A jumps 10% during every February, B never moves
    for y in range(2019, 2024):
        feb = idx[(idx.year == y) & (idx.month == 2)]
        close.loc[feb[-1]:, "A"] *= 1.10
    panel = {"close": close, "open": close, "high": close, "low": close, "volume": close * 0 + 1e6}
    sc = pl.scores(panel, close.mean(axis=1))["same_month"]
    jan_end_2023 = idx[(idx.year == 2023) & (idx.month == 1)][-1]   # a Tuesday, before Jan 31 calendar end
    assert sc.loc[jan_end_2023, "A"] > sc.loc[jan_end_2023, "B"]
    mar_end_2023 = idx[(idx.year == 2023) & (idx.month == 3)][-1]
    assert abs(sc.loc[mar_end_2023, "A"] - sc.loc[mar_end_2023, "B"]) < 1e-9


def test_pattern_scores_only_matches_full():
    import numpy as np, pandas as pd
    from fundforge.backtest import pattern_lab as pl
    idx = pd.bdate_range("2018-01-01", periods=400)
    rng = np.random.default_rng(3)
    close = pd.DataFrame(100 * np.cumprod(1 + rng.normal(0, 0.01, (400, 8)), axis=0), index=idx,
                         columns=list("ABCDEFGH"))
    panel = {"close": close, "open": close, "high": close, "low": close, "volume": close * 0 + 1e6}
    bench = close.mean(axis=1)
    full = pl.scores(panel, bench)
    for k in ("momentum_lowvol", "same_month", "low_beta"):
        one = pl.scores(panel, bench, only={k})
        assert set(one) == {k}
        pd.testing.assert_frame_equal(one[k], full[k])


def test_price_cache_fetches_older_years_once(tmp_path, monkeypatch):
    import sys, types
    from datetime import date
    import pandas as pd
    from fundforge.data.prices import YFinanceProvider as YahooProvider
    calls = []

    def fake_download(batch, start, end, **kw):
        calls.append(start)
        idx = pd.bdate_range(start, pd.Timestamp(end) - pd.Timedelta(days=1))
        df = pd.DataFrame({"Open": 1.0, "High": 1.0, "Low": 1.0, "Close": 1.0, "Volume": 1.0}, index=idx)
        return pd.concat({batch[0]: df}, axis=1)
    monkeypatch.setitem(sys.modules, "yfinance", types.SimpleNamespace(download=fake_download))
    p = YahooProvider(cache_dir=str(tmp_path), pause_s=0)
    end = date(2026, 12, 18)
    p.history(["AAA"], date(2020, 12, 18), end)
    assert len(calls) == 1
    got = p.history(["AAA"], date(2015, 12, 18), end)          # asks for 5 more years
    assert len(calls) == 2 and calls[-1].startswith("2015-12-18")
    assert got["AAA"].index[0] <= pd.Timestamp("2015-12-21")
    p.history(["AAA"], date(2015, 12, 18), end)                 # already filled: no new download
    assert len(calls) == 2


def test_sp500_membership_uses_join_and_leave_dates(tmp_path):
    import pandas as pd
    from fundforge.data.universe import sp500_member_mask
    (tmp_path / "sp500_start_end.csv").write_text(
        "ticker,company,start_date,end_date\n"
        "SMCI,,2024-03-18,\n"
        "FB,,2013-12-23,2022-06-09\nMETA,,2022-06-09,\n"
        "OLD,,2010-01-04,2019-05-01\nBRK.B,,2010-02-16,\n")
    import os, time
    os.utime(tmp_path / "sp500_start_end.csv", (time.time(), time.time()))
    idx = pd.bdate_range("2018-01-01", "2026-12-18")
    m = sp500_member_mask(idx, ["SMCI", "META", "OLD", "BRK-B"], data_dir=str(tmp_path))
    assert not m.loc["2023-06-01", "SMCI"] and m.loc["2024-06-03", "SMCI"]     # only after it joined
    assert m.loc["2018-06-01", "META"] and m.loc["2026-12-01", "META"]          # old ticker FB counts
    assert m.loc["2018-06-01", "OLD"] and not m.loc["2020-06-01", "OLD"]        # left in 2019
    assert m.loc["2020-06-01", "BRK-B"]


def test_pattern_side_test_tracks_top10_without_trading(tmp_path):
    import types
    from fundforge.engine import Engine
    from fundforge.pipeline import Pipeline
    from fundforge.storage import Store
    cfg = Config.load("config/paper_3day.yaml", overrides={"data": {"provider": "synthetic"},
                                                           "db_path": str(tmp_path / "s.db")})
    cfg.set("markets.NSE.universe", "nse_large")
    st = Pipeline(cfg).build("NSE")
    fake = types.SimpleNamespace(cfg=cfg, store=Store(str(tmp_path / "s.db")), _shadow_ret=Engine._shadow_ret)
    cfg.set("pattern_shadow.patterns", ["momentum_nse"])
    fake._one_shadow = lambda m, s, p: Engine._one_shadow(fake, m, s, p)
    out = Engine.pattern_shadow(fake, "NSE", st)
    assert out and len(out["picks"]) == 10 and out["pattern"] == "momentum_nse"
    assert abs(out["return_pct"] - (-0.0022)) < 1e-9          # day one: only the entry cost
    assert not any("JSW" in t for t in out["picks"])
    # next day prices of the picks rise 10% -> side test shows about +10%
    st.panel["close"].loc[st.panel["close"].index[-1], out["picks"]] *= 1.10
    out2 = Engine.pattern_shadow(fake, "NSE", st)
    assert 0.09 < out2["return_pct"] < 0.10 and out2["picks"] == out["picks"]


def test_pattern_miner_finds_a_planted_rule_and_scores_it_after_costs():
    import numpy as np, pandas as pd
    from fundforge.backtest import pattern_miner as pm
    rng = np.random.default_rng(5)
    idx = pd.bdate_range("2015-01-01", "2026-12-18")
    n = 40
    cols = [f"S{i}" for i in range(n)]
    r = rng.normal(0.0003, 0.012, (len(idx), n))
    # planted: a stock's drift this month follows its drift over the last 3 months (persistent trend)
    me = pd.Series(np.arange(len(idx)), index=idx).groupby([idx.year, idx.month]).last().values
    drift = np.zeros(n)
    for a, b in zip(me[:-1], me[1:]):
        drift = 0.8 * drift + rng.normal(0, 0.002, n)
        r[a + 1:b + 1] += drift
    close = pd.DataFrame(100 * np.cumprod(1 + r, axis=0), index=idx, columns=cols)
    panel = {"close": close, "open": close.shift(1).bfill(), "high": close * 1.01, "low": close * 0.99,
             "volume": pd.DataFrame(1e6, index=idx, columns=cols)}
    me_idx, feats, fwd = pm.month_features(panel, close.mean(axis=1))
    assert set(feats) == set(pm.PLAIN)
    book = pm.MarketBook(me_idx, feats, fwd, pd.DataFrame(True, index=me_idx, columns=cols), cost=0.002)
    good = pm.stats(book.run((("r63", 1),)))
    bad = pm.stats(book.run((("r63", -1),)))
    assert good["yearly"] > 0.05 and good["t"] > 2 and bad["yearly"] < 0
    assert len(pm.candidates(list(pm.PLAIN))) == 2 * 25 + 4 * 300


def test_mined_rule_side_test_and_email_lines(tmp_path):
    import types
    from fundforge.engine import Engine
    from fundforge.pipeline import Pipeline
    from fundforge.storage import Store
    from fundforge.email_report import _shadow_row
    cfg = Config.load("config/paper_3day.yaml", overrides={"data": {"provider": "synthetic"},
                                                           "db_path": str(tmp_path / "s.db")})
    cfg.set("markets.NSE.universe", "nse_large")
    st = Pipeline(cfg).build("NSE")
    fake = types.SimpleNamespace(cfg=cfg, store=Store(str(tmp_path / "s.db")), _shadow_ret=Engine._shadow_ret)
    fake._one_shadow = lambda m, s, p: Engine._one_shadow(fake, m, s, p)
    out = Engine.pattern_shadow(fake, "NSE", st)
    assert isinstance(out, list) and [x["pattern"] for x in out] == ["momentum_nse", "vol252+consist12"]
    assert all(len(x["picks"]) == 10 for x in out)
    html = _shadow_row({"pattern_shadow": out})
    assert "Momentum" in html and "Jumpy stocks that rose most months" in html


def test_luck_check_sees_size_clustering_but_not_direction():
    import numpy as np, pandas as pd
    from fundforge.backtest.luck_check import index_checks
    rng = np.random.default_rng(9)
    n = 2700
    vol = np.empty(n); vol[0] = 0.01
    for i in range(1, n):                      # calm and jumpy spells, but direction is a coin flip
        vol[i] = 0.002 + 0.9 * vol[i - 1] + 0.08 * abs(rng.normal(0, vol[i - 1]))
    r = pd.Series(rng.normal(0, 1, n) * vol, index=pd.bdate_range("2016-01-01", periods=n))
    out = "\n".join(index_checks(r))
    line = lambda key: next(l for l in out.splitlines() if key in l)
    assert "chance" in line("today's direction")
    assert "REAL" in line("today's SIZE")


def test_strategy_lab_rules_and_costs():
    import numpy as np, pandas as pd
    from fundforge.backtest import strategy_lab as sl
    from fundforge.backtest.pattern_miner import MarketBook
    me = pd.date_range("2019-01-31", periods=24, freq="ME")
    cols = [f"S{i}" for i in range(20)]
    fwd = pd.DataFrame(0.01, index=me, columns=cols)
    fwd[cols[:10]] = 0.03                                    # the 10 best stocks earn 3% a month
    feats = {"r21": pd.DataFrame(np.tile(np.arange(20, 0, -1.0), (24, 1)), index=me, columns=cols)}
    book = MarketBook(me, feats, fwd, pd.DataFrame(True, index=me, columns=cols), cost=0.001)
    score = book.ranks["r21"]
    out = sl.run(book, score, np.ones(24), cost=0.001)
    assert abs(out[0] - (0.03 - 0.001)) < 1e-9               # first month pays the buy cost
    assert abs(out[1] - 0.03) < 1e-9                         # same picks: no cost
    half = sl.run(book, score, np.full(24, 0.5), cost=0.001)
    assert abs(half[1] - 0.015) < 1e-9                       # half invested, rest in cash
    good = {"half1_vs_index": 0.01, "half2_vs_index": 0.02, "worst_fall": -0.25, "index_worst_fall": -0.22}
    assert sl.qualifies(good)
    assert not sl.qualifies({**good, "worst_fall": -0.30})   # more than 5 points deeper than the index
    assert not sl.qualifies({**good, "half2_vs_index": -0.01})


def test_live_ai_picker_and_risk_controls(tmp_path):
    from fundforge.pipeline import Pipeline, risk_exposure, vol_scale, compute_targets
    from fundforge.backtest.strategy_lab import ai_scores_now
    cfg = Config.load("config/paper_3day.yaml", overrides={"data": {"provider": "synthetic"},
                                                           "db_path": str(tmp_path / "s.db")})
    cfg.set("markets.NSE.universe", "nse_large")
    st = Pipeline(cfg).build("NSE")
    sc = ai_scores_now(st.panel, st.bench, st.eligible)
    assert len(sc) >= 10 and sc.notna().all()
    d = st.dates[-1]
    assert risk_exposure(st, d, "plain") == 1.0
    assert risk_exposure(st, d, "trend") in (0.0, 1.0)
    picks = list(sc.sort_values().index[-10:])
    assert 0 < vol_scale(st, d, picks) <= 1.0
    cfg.set("markets.NSE.strategy.risk_control", "vol")
    cfg.set("markets.NSE.strategy.weighting", "equal")
    t, table, _ = compute_targets(st, d, sc.rank(pct=True), set(), cfg, equity=1e7)
    assert t and sum(t.values()) <= cfg.get("risk.max_gross_exposure") + 1e-9


def test_bounce_side_test_buys_after_big_drop_and_sells_next_close(tmp_path):
    import types
    import pandas as pd
    from fundforge.engine import Engine
    from fundforge.storage import Store
    from fundforge.email_report import _shadow_row
    cfg = Config.load("config/paper_3day.yaml", overrides={"db_path": str(tmp_path / "s.db")})
    fake = types.SimpleNamespace(cfg=cfg, store=Store(str(tmp_path / "s.db")))
    idx = pd.bdate_range("2026-12-14", periods=5)
    prices = [100.0, 100.0, 97.0, 98.94, 99.0]          # day 3 falls 3%, day 4 bounces 2%
    for n in range(2, 6):
        st = types.SimpleNamespace(bench=pd.Series(prices[:n], index=idx[:n]))
        out = Engine.bounce_shadow(fake, "NSE", st)
        Engine.bounce_shadow(fake, "NSE", st)              # running twice on the same close changes nothing
    assert out["trades"] == 1 and abs(out["total_pct"] - (98.94 / 97 - 1 - 0.001)) < 1e-9
    assert Engine.bounce_shadow(fake, "US", st) is None
    assert "bounce" in _shadow_row({"bounce_shadow": out})


def _yahoo_with(monkeypatch, tmp_path, frames):
    """YFinanceProvider whose downloads return frames[ticker] (sliced to the asked dates)."""
    import sys, types
    from fundforge.data.prices import YFinanceProvider
    calls = []

    def dl(batch, start=None, end=None, **k):
        calls.append((tuple(batch), start))
        out = {}
        for t in batch:
            f = frames[t]
            out[t] = f[(f.index >= start) & (f.index < end)].rename(columns=str.capitalize)
        return pd.concat(out, axis=1)
    monkeypatch.setitem(sys.modules, "yfinance", types.SimpleNamespace(download=dl))
    return YFinanceProvider(tmp_path, pause_s=0), calls


MOMENTUM = {"pattern": "momentum_nse", "risk_control": "plain", "weighting": "equal", "top_by_turnover": 120,
            "signal_weights": {"ml": 1.0, "sentiment": 0.0, "manipulation_penalty": 1.0}}


def _pick_stocks(cfg):
    """Make NSE a stock-picking market (the live config may hold funds instead)."""
    cfg.set("markets.NSE.universe", "nse_large")
    cfg.set("markets.NSE.max_position_pct", 0.25)
    cfg.set("markets.NSE.strategy", dict(MOMENTUM))
    return cfg


def _bars(closes, last):
    idx = pd.bdate_range(end=last, periods=len(closes))
    return pd.DataFrame({k: closes for k in ("open", "high", "low", "close")} | {"volume": 1e6}, index=idx, dtype=float)


def test_half_day_price_is_replaced_by_the_real_close(tmp_path, monkeypatch):
    """22 Dec bug: prices saved in the morning were reused as the day's close."""
    import os
    from datetime import timedelta
    from fundforge.data import prices as pr
    closed = pr.last_close_moment("AAA.NS")
    day = closed.date()
    frames = {"AAA.NS": _bars([100.0, 101, 102, 103], day)}
    p, calls = _yahoo_with(monkeypatch, tmp_path, frames)
    p.history(["AAA.NS"], day - timedelta(days=20))
    f = p._cache_path("AAA.NS")
    morning = (closed - timedelta(hours=5)).timestamp()       # pretend it was saved during the session
    os.utime(f, (morning, morning)); p._tried.clear()
    frames["AAA.NS"].iloc[-1, 3] = 110.0                      # the real close was different
    assert p.history(["AAA.NS"], day - timedelta(days=20))["AAA.NS"]["close"].iloc[-1] == 110.0
    n = len(calls)
    late = (closed + timedelta(hours=1)).timestamp()
    os.utime(f, (late, late)); p._tried.clear()
    p.history(["AAA.NS"], day - timedelta(days=20))
    assert len(calls) == n                                    # final bar in hand: no more downloads
    # yesterday's bar only (what happened to Hong Kong): must look again
    frames["AAA.NS"].iloc[:-1].to_csv(f); os.utime(f, (late, late)); p._tried.clear()
    assert p.history(["AAA.NS"], day - timedelta(days=20))["AAA.NS"].index[-1].date() == day


def test_old_prices_follow_a_dividend_or_split(tmp_path, monkeypatch):
    from fundforge.data.prices import YFinanceProvider
    old = _bars([100.0, 100, 100, 100, 100], "2026-12-18")
    new = _bars([49.0, 49, 50, 50], "2026-12-21")             # 1:2 split, Yahoo halved the past
    joined, ratio = YFinanceProvider._join(old, new)
    assert abs(ratio - 0.49) < 1e-9 and joined["close"].max() <= 50   # no fake -50% day


def test_ledger_replays_orders_at_real_closes(tmp_path):
    from zoneinfo import ZoneInfo
    from datetime import date
    from fundforge.execution.paper import PaperBroker
    from fundforge.ledger import rebuild_equity
    from fundforge.storage import Store
    cfg = Config.load("config/paper_3day.yaml", overrides={"db_path": str(tmp_path / "l.db")})
    st = Store(str(tmp_path / "l.db"))
    b = PaperBroker("NSE", st, 10000, 12, flat_fee_per_sell=16)
    for i, (t, side, q, px, ts) in enumerate([("A", "BUY", 10, 100, "2026-12-21T06:00:00+00:00"),
                                              ("A", "SELL", 4, 120, "2026-12-22T06:00:00+00:00")]):
        r = b.place(t, side, q, px, f"c{i}")
        st.record_order("NSE", t, side, q, r.avg_price, "filled", "", "paper", client_id=f"c{i}", ts=ts)
    st.record_equity("NSE", 1.0, 1.0, None, "paper", ts="2026-12-21")                # a wrong old number
    idx = pd.to_datetime(["2026-12-21", "2026-12-22"])
    close = pd.DataFrame({"A": [110.0, 130.0]}, index=idx)
    ch = rebuild_equity(st, cfg, "NSE", close, pd.Series([1.0, 2.0], index=idx), ZoneInfo("Asia/Kolkata"), date(2026, 12, 22))
    eq = st.equity_curve("NSE").set_index("ts")["equity"]
    day1 = 10000 - 10 * 100 * 1.0005 * 1.0012 + 10 * 110
    assert abs(eq["2026-12-21"] - day1) < 1e-6 and abs(eq["2026-12-22"] - (b.cash() + 6 * 130)) < 1e-6
    assert len(ch) == 2
    st.set_cash("NSE", 5.0)                                   # doesn't reconcile: touch nothing
    assert rebuild_equity(st, cfg, "NSE", close * 2, pd.Series([1.0, 2.0], index=idx), ZoneInfo("Asia/Kolkata"),
                          date(2026, 12, 22)) == []


def test_close_job_waits_for_final_prices(tmp_path):
    from fundforge.engine import Engine
    cfg = Config.load("config/paper_3day.yaml", overrides={"db_path": str(tmp_path / "w.db"),
                                                           "data": {"provider": "synthetic"}})
    cfg.set("markets.NSE.universe", "nse_large")
    e = Engine(cfg)
    e.cfg.set("data.provider", "yfinance")
    e.closes_ready = lambda m, s: False
    mk = e.markets["NSE"]
    from datetime import datetime as dt
    mk_now = dt.combine(date(2026, 12, 22), dt.strptime("15:55", "%H:%M").time(), tzinfo=mk.tz)
    type(mk).now, keep = (lambda self: mk_now), type(mk).now
    try:
        assert e.job_daily("NSE") == {"waiting": True}
    finally:
        type(mk).now = keep
    assert e.store.equity_curve("NSE").empty                 # nothing wrong gets saved


def test_real_lots_and_slot_size_for_a_small_account(tmp_path, monkeypatch):
    from fundforge.data import lots as L
    from fundforge.pipeline import Pipeline, compute_targets
    from fundforge.strategy.portfolio import targets_to_orders
    table = L.Lots(1000, {"AAA.HK": 400})
    o = targets_to_orders({"AAA.HK": 0.5, "BBB.HK": 0.5}, 10000, {"AAA.HK": 5.0, "BBB.HK": 6.0}, {}, table, 0.01,
                          max_pos=0.6)
    assert {x.ticker: x.qty for x in o} == {"AAA.HK": 1200}      # 400s; one lot of BBB (6,000) doesn't fit
    # India bug of 22 Dec: 5 slots of 19%, but the check allowed 25% -> one slot stayed empty
    cfg = Config.load("config/paper_3day.yaml", overrides={"data": {"provider": "synthetic"}})
    _pick_stocks(cfg)
    st = Pipeline(cfg).build("NSE")
    d = st.panel["close"].index[-1]
    elig = [t for t in st.panel["close"].columns if bool(st.eligible.loc[d].get(t, False))][:12]
    st.panel["close"].loc[d, elig] = 500.0
    st.panel["close"].loc[d, elig[0]] = 2_200.0                   # 22% of the account: above a 19% slot
    t, _, _ = compute_targets(st, d, pd.Series(np.linspace(1, 0, 12), index=elig), set(), cfg, equity=10000)
    assert elig[0] not in t and len(t) == 5


def test_only_most_traded_stocks_can_be_picked_and_news_has_no_say():
    from fundforge.pipeline import Pipeline, compute_targets
    cfg = Config.load("config/paper_3day.yaml", overrides={"data": {"provider": "synthetic"}})
    _pick_stocks(cfg)
    cfg.set("markets.NSE.strategy.top_by_turnover", 10)
    st = Pipeline(cfg).build("NSE")
    d = st.panel["close"].index[-1]
    tov = (st.panel["close"] * st.panel["volume"]).iloc[-20:].mean()
    top = set(tov.nlargest(10).index)
    sc = pd.Series(np.linspace(1, 0, len(tov)), index=tov.sort_values().index)     # best score = least traded
    t, _, _ = compute_targets(st, d, sc, set(), cfg, equity=1e7)
    assert t and set(t) <= top


def test_live_config_holds_funds_and_retries_a_failed_buy(tmp_path):
    from fundforge.engine import Engine
    from fundforge.pipeline import funds_of
    cfg = Config.load("config/paper_3day.yaml", overrides={"data": {"provider": "synthetic"},
                                                           "db_path": str(tmp_path / "f.db")})
    cfg.set("markets.NSE.universe", "nse_large")
    three = {"NIFTYBEES.NS", "JUNIORBEES.NS", "GOLDBEES.NS"}
    assert set(funds_of(cfg, "NSE")) == three and set(funds_of(cfg, "US")) == {"SPY"}
    e = Engine(cfg)
    b = e.broker("NSE")
    b.place("TCS.NS", "BUY", 1, 500.0, "old")                  # a stock held from before the switch
    px = {"NIFTYBEES.NS": 280.0, "JUNIORBEES.NS": 800.0, "GOLDBEES.NS": 120.0, "TCS.NS": 500.0}
    build = e.pipe.build

    def cheap(m, end=None):                                    # give the made-up funds realistic prices
        st = build(m, end)
        for t, p in px.items():
            if t in st.panel["close"]:
                st.panel["close"].loc[st.panel["close"].index[-1], t] = p
        return st
    e.pipe.build = cheap
    e.pipe.provider.latest_prices = lambda ts: {t: px[t] for t in ts if t in px}
    e.job_rebalance("NSE")
    pos = b.positions()
    assert set(pos) == three and b.cash() < 0.15 * 10000       # the stock is sold, the money is in the funds
    assert not e.store.kv_get("retry_funds:NSE")
    # a buy that fails (here: buying blocked by the stop rule) is remembered and tried again
    e2 = Engine(Config.load("config/paper_3day.yaml", overrides={"data": {"provider": "synthetic"},
                                                                 "db_path": str(tmp_path / "g.db")}))
    e2.cfg.set("markets.NSE.universe", "nse_large")
    e2.pipe.build, build2 = cheap, None
    e2.pipe.provider.latest_prices = lambda ts: {t: px[t] for t in ts if t in px}
    e2.risk.trip_kill("test", "NSE")
    e2.job_rebalance("NSE")
    assert set(e2.store.kv_get("retry_funds:NSE")) == three


def test_fake_crashes_are_repaired_and_real_ones_kept():
    from fundforge.data.prices import repair_jumps
    base = _bars(list(np.linspace(100, 120, 30)), "2026-12-18")
    glitch = base.copy()
    glitch.iloc[10:14, :4] /= 10                              # a missed 1:10 split for four days
    assert np.allclose(repair_jumps(glitch)["close"], base["close"])
    missed = base.copy()
    missed.iloc[15:, :4] /= 5                                 # a 1:5 split never applied to the past
    r = repair_jumps(missed)["close"]
    assert r.pct_change().abs().max() < 0.02
    crash = base.copy()
    crash.iloc[15:, :4] *= 0.41                               # a real -59% day (not a split, no way back)
    assert repair_jumps(crash)["close"].equals(crash["close"])
    assert repair_jumps(base) is base


def test_fund_lab_rules_use_only_the_past_and_pay_costs():
    from fundforge.backtest.fund_lab import simulate, weights
    idx = pd.bdate_range("2018-01-01", periods=900)
    up, down = 100 * 1.0005 ** np.arange(900), 100 * 0.9995 ** np.arange(900)
    px = pd.DataFrame({"IDX": down, "UP": up, "UP2": up * 1.0, "DN": down}, index=idx)
    w = weights("best2", px, 0, None)
    assert set(w) == {"UP", "UP2"}
    assert weights("trend", px, 0, None).keys() == {"UP", "UP2"}
    e, tr, fees = simulate(px, "best2", 10000, 0.0017, 16, True)
    i, _, _ = simulate(px, "index", 10000, 0.0017, 16, True)
    assert e.iloc[-1] > 10000 > i.iloc[-1] and tr <= 4        # the same two funds all along: almost no trading
    changed = px.copy()
    changed.iloc[700:] *= 3                                   # a different future changes nothing before it
    e2, _, _ = simulate(changed, "best2", 10000, 0.0017, 16, True)
    assert np.allclose(e.loc[:idx[699]], e2.loc[:idx[699]])


def test_world_lab_rules_use_only_the_past_and_account_pays_costs():
    from fundforge.backtest.world_lab import account, alpha_t, fund_weights, net, orders, rules
    rng = np.random.default_rng(5)
    idx = pd.bdate_range("2015-01-01", periods=900)
    c = pd.Series(100 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, 900))), index=idx)
    d = pd.DataFrame({"open": c.shift(1).fillna(100), "high": c * 1.006, "low": c * 0.993, "close": c, "volume": 1.0})
    d["high"] = d[["open", "high", "close"]].max(axis=1)
    d["low"] = d[["open", "low", "close"]].min(axis=1)
    a = rules(d)
    cut = 640
    b = rules(d.iloc[:cut])
    n = 0
    for fam, vs in a.items():
        for name, e in vs.items():
            n += 1
            assert e.between(0, 2).all(), name
            stop = cut - 25 if fam == "month turn" else cut - 1   # month-turn needs the exchange calendar, not prices
            assert np.allclose(e.iloc[:stop], b[fam][name].iloc[:stop]), name
    assert n > 100
    # a signal earns the NEXT day's move, never the one that produced it
    r = pd.Series([0.0, 0.10, 0.0, 0.0], index=idx[:4])
    zero = r * 0
    same_day = pd.Series([0.0, 1.0, 1.0, 1.0], index=idx[:4])
    assert net(same_day, r, zero).sum() < 0 < net(pd.Series(1.0, idx[:4]), r, zero).sum()
    # account: fills at the next open, whole units, fee per sale
    px = pd.DataFrame({"F": [100.0, 110, 120, 130]}, index=idx[:4])
    op = pd.DataFrame({"F": [100.0, 105, 115, 125]}, index=idx[:4])
    eq, trades = account(px, op, {0: {"F": 1.0}, 2: {}}, 0, 1000, 0.0, 16, True)
    assert trades == 2 and abs(eq.iloc[-1] - (1000 + 9 * 20 - 16)) < 1e-9
    assert fund_weights(1.5, "A", "B", "C") == {"A": 0.5, "B": 0.5} and fund_weights(0.4, "A", None, "C") == {"A": 0.4, "C": 0.6}
    assert list(orders(pd.Series([1, 1, 2, 2, 0.0]), "A", "B", None)) == [0, 2, 4]
    m = pd.Series(rng.normal(0, 0.01, 900), index=idx)
    extra, t = alpha_t(m * 0.5 + 0.0005, m)
    assert abs(extra - 0.126) < 1e-6 and t > 100


def test_ipo_lab_reads_pages_and_prices_the_lottery():
    from fundforge.backtest import ipo_lab as I
    row = ('<table><tr><td><a href="https://www.ipoguru.in/ipo/abc-ltd-ipo">ABC Ltd IPO</a></td><td>18 Dec 2026</td><td>₹127</td>'
           '<td>₹166</td><td>+30.71%</td><td>132.55x</td><td>₹1329.36 Cr</td></tr><tr><td>Open IPO</td></tr></table>')
    r = I.parse_list(row)
    assert len(r) == 1 and r[0]["slug"] == "abc-ltd-ipo" and (r[0]["issue"], r[0]["open"]) == (127, 166)
    r2 = I.parse_list(row.replace("₹127", "127").replace("₹166", "166").replace("₹1329.36", "1329.36"))
    assert (r2[0]["issue"], r2[0]["open"]) == (127, 166)
    s = I.parse_subs('<p>SBI Funds Management IPO was subscribed 41.66 times when bidding closed on 16 Jul 2026: QIB 140.11x, '
                     'NII 22.51x, Retail 3.6x.</p><div>~43.8% chance per PAN - 47,56,603 applicants for 20,81,741 allotment slots. '
                     'Winners get exactly <strong>1 lot (₹14,924)</strong></div>')
    assert s["qib"] == 140.11 and s["retail"] == 3.6 and abs(s["odds"] - 0.438) < 1e-9 and s["lot"] == 14924
    assert I.parse_subs("<p>nothing here</p>") is None
    rng = np.random.default_rng(0)
    rows = []
    for i in range(300):
        q, day = float(rng.choice([2, 60])), pd.Timestamp("2023-01-02") + pd.Timedelta(days=int(i * 4.8))
        rows.append({"slug": f"x{i}", "listed": (day + pd.Timedelta(days=3)).strftime("%Y-%m-%d"), "issue": 100.0,
                     "open": 100 * (1 + (0.2 if q == 60 else -0.05) + rng.normal(0, 0.05)), "total": q, "closed": day.strftime("%d %b %Y"),
                     "qib": q, "nii": q, "retail": 4.0 if q == 60 else 0.8, "odds": 0.3 if q == 60 else 1.0, "odds_real": True, "lot": 15000.0})
    future = {**rows[-1], "slug": "not-listed-yet", "listed": "2099-01-05", "closed": "02 Jan 2099", "open": 15000.0}
    d = I.prepare(pd.DataFrame(rows + [future]))
    assert "not-listed-yet" not in set(d.slug)
    hot = d[d.qib == 60]
    assert hot.worth.mean() > 600 and d[d.qib == 2].worth.mean() < -500      # cold IPOs: always drawn, usually a loss
    a = I.account(hot[hot.listed.dt.year == 2025], 1, 500)
    assert a["drawn"] <= a["applied"] <= 80 and a["mean"] > 0
    assert "2026: PASS" in I.report(pd.DataFrame(rows))


def test_ipo_desk_applies_draws_and_sells_on_paper():
    from datetime import date as D
    from fundforge import ipo_desk as K

    class Mem(dict):
        def kv_get(self, k, default=None): return self.get(k, default)
        def kv_set(self, k, v): self[k] = v

    def listing(day2=""):
        r = lambda s, n, w: f'<tr><td><a href="/ipo/{s}">{n} IPO</a></td><td>Closes today</td><td>{w}</td><td>27 shares ₹14,553</td><td>₹512-539</td></tr>'
        return "<table>" + r("hot-ipo", "Hot", "18-22 Dec 2026") + r("crowd-ipo", "Crowd", "18 Dec – 22 Dec 2026") \
            + r("later-ipo", "Later", "28-30 Dec 2026") + r("jsw-x-ipo", "JSW X", "18-22 Dec 2026") + day2 + "</table>"
    live = lambda q, s: (f"<p>The Hot IPO has been subscribed <strong>50x</strong> times overall. Retail investors have shown interest with bids for "
                         f"<strong>{s}x</strong> the shares available. Qualified Institutional Buyers (QIBs) have subscribed <strong>{q}x</strong>. "
                         f"exactly <strong>1 lot (₹14,553)</strong></p>")

    class P:
        def __init__(self, d): self.d, self.asked = d, []
        def get(self, path): self.asked.append(path); return self.d[path]
    rows = K.closing_dates(listing(), D(2026, 12, 22))
    assert {r["slug"]: r["closes"] for r in rows}["later-ipo"] == "2026-12-30" and rows[0]["name"] == "Hot"
    st = Mem()
    p = P({"/mainboard-ipos": listing(), "/ipo-subscription/hot-ipo": live(140, 4), "/ipo-subscription/crowd-ipo": live(40, 30),
           "/ipo-subscription/jsw-x-ipo": live(200, 2)})
    txt = K.run(st, p, D(2026, 12, 22), early=True)                    # 2:40 pm
    d = {a["slug"]: a["decision"] for a in st["ipo_desk"]["apps"]}
    assert d == {"hot-ipo": "APPLY", "crowd-ipo": "WAIT", "jsw-x-ipo": "SKIP"} and "APPLY Hot" in txt and "LATE" not in txt
    K.run(st, p, D(2026, 12, 22))                                      # 4:05 pm: still too crowded -> final no
    assert {a["slug"]: a["decision"] for a in st["ipo_desk"]["apps"]}["crowd-ipo"] == "SKIP" and len(st["ipo_desk"]["apps"]) == 3
    m3 = Mem()                                                         # passes only at 4:05 pm: applied on paper, marked late
    K.run(m3, P({"/mainboard-ipos": listing().replace("crowd", "slow"), "/ipo-subscription/hot-ipo": live(2, 4),
                 "/ipo-subscription/slow-ipo": live(2, 30), "/ipo-subscription/jsw-x-ipo": live(2, 2)}), D(2026, 12, 22), early=True)
    txt = K.run(m3, P({"/mainboard-ipos": listing().replace("crowd", "slow"), "/ipo-subscription/hot-ipo": live(90, 5),
                       "/ipo-subscription/slow-ipo": live(2, 30), "/ipo-subscription/jsw-x-ipo": live(2, 2)}), D(2026, 12, 22))
    assert "APPLY (LATE) Hot" in txt and next(a for a in m3["ipo_desk"]["apps"] if a["slug"] == "hot-ipo")["early"]["qib"] == 2
    assert K.busy(st["ipo_desk"]["apps"], D(2026, 12, 23))["slug"] == "hot-ipo"
    done = ("<p>Hot IPO was subscribed 50 times when bidding closed on 22 Dec 2026: QIB 140x, NII 20x, Retail 4x.</p>"
            "~100% chance per PAN 1 lot (₹14,553)")
    out = '<tr><td><a href="/ipo/hot-ipo">Hot IPO</a></td><td>24 Dec 2026</td><td>₹539</td><td>₹700</td><td>+29.9%</td><td>50x</td><td>₹100 Cr</td></tr>'
    txt = K.run(st, P({"/mainboard-ipos": "<table>" + out + "</table>", "/ipo-subscription/hot-ipo": done}), D(2026, 12, 24))
    a = next(x for x in st["ipo_desk"]["apps"] if x["slug"] == "hot-ipo")
    want = 14553 * 700 / 539
    assert a["drawn"] and abs(a["money"] - (want - 14553 - 16 - 0.004 * want)) < 0.01 and "sold at listing" in txt
    assert K.busy(st["ipo_desk"]["apps"], D(2026, 12, 24)) is None
    class No:
        def get(self, path): raise K.Blocked("429")
    assert "NOT CHECKED" in K.run(Mem(), No(), D(2026, 12, 22))
    hand = [{"slug": "h1", "name": "H1", "closes": "2026-12-22", "qib": 85.5, "retail": 21, "lot": 14553, "seen": "2026-12-22T14:34"},
            {"slug": "h2", "name": "H2", "closes": "2026-12-22", "qib": 80, "retail": 5, "lot": 14553, "seen": "2026-12-22T17:20"}]
    m2 = Mem()
    K.run(m2, No(), D(2026, 12, 22), seen=hand)
    assert [a["decision"] for a in m2["ipo_desk"]["apps"]] == ["APPLY", "SKIP"]
    K.run(m2, No(), D(2026, 12, 29), seen=[{**hand[0], "odds": 1.0, "open": 700, "issue": 539}, hand[1]])
    assert m2["ipo_desk"]["apps"][0]["money"] > 4000 and len(m2["ipo_desk"]["apps"]) == 2
    lost = K.settle({"slug": "z", "decision": "APPLY", "closes": "2026-12-22"}, 0.0, None, None)
    assert lost["money"] == 0 and not lost["drawn"]


def test_email_never_calls_an_older_session_today():
    from fundforge.email_report import render_email, subject_line
    a = {"market": "NSE", "currency": "INR", "starting_capital": 10000, "day": "2026-12-22", "equity": 9938, "cash": 2488,
         "day_pnl": -32.58, "day_pct": -0.0033, "total_pnl": -62, "total_pct": -0.0062, "positions": [], "orders": []}
    b = {**a, "market": "US", "currency": "USD", "day": "2026-12-21", "bounce_shadow": {"since": "2026-12-22", "trades": 0}}
    h = render_email([a, b], [], "Day 2", {"USD": 92.66}, notes=["Correction <x>"], tests=False)
    assert "</b> today" in h and "</b> Mon 21 Dec" in h and "Correction &lt;x&gt;" in h and "SIDE TESTS" not in h
    assert "SIDE TESTS" in render_email([a, b], [], "Day 2", {"USD": 92.66})
    assert "(Mon)" in subject_line([a, b], "Day 2")


INDIA_DAYS_1_2 = [("2026-12-21", "ADANIPORTS.NS", "BUY", 1, 1817.11), ("2026-12-21", "KOTAKBANK.NS", "BUY", 4, 522.7112372),
                  ("2026-12-21", "MAHABANK.NS", "BUY", 18, 88.69), ("2026-12-21", "MAHABANK.NS", "SELL", 18, 88.64),
                  ("2026-12-22", "ADANIPORTS.NS", "SELL", 1, 1806.996), ("2026-12-22", "ETERNAL.NS", "BUY", 5, 399.0494311),
                  ("2026-12-22", "KALYANKJIL.NS", "BUY", 3, 692.5461122), ("2026-12-22", "MOTILALOFS.NS", "BUY", 1, 1287.3433011)]


def test_loss_split_on_the_real_india_trades():
    from fundforge.fees import order_fee, split_pnl
    from fundforge.why import by_stock
    mc = {"cost_bps_per_side": 12, "flat_fee_per_sell": 16, "starting_capital": 10000}
    s = split_pnl(INDIA_DAYS_1_2, mc, -61.91)
    assert abs(s["shares"] + s["costs"] + 61.91) < 0.01 and -57 < s["costs"] < -56 and -6 < s["shares"] < -5
    last = {"KOTAKBANK.NS": 514.25, "ETERNAL.NS": 397.95, "KALYANKJIL.NS": 701.0, "MOTILALOFS.NS": 1299.70}
    b = by_stock(INDIA_DAYS_1_2, mc, last)
    assert abs(sum(r["shares"] + r["costs"] for r in b.values()) + 61.91) < 0.5
    assert b["MAHABANK.NS"]["costs"] < -20 and not b["MAHABANK.NS"]["held"] and b["KOTAKBANK.NS"]["held"]
    # from 23 Dec: same-day sale pays no demat fee, Hong Kong pays the broker minimum
    assert order_fee("SELL", 18, 88.64, 0.0012, 16, 0, bought_today=18) < 2 < 16 < order_fee("SELL", 18, 88.64, 0.0012, 16, 0)
    assert order_fee("BUY", 100, 13.3, 0.002, 0, 18) == 18


def test_paper_broker_and_ledger_agree_under_dated_fee_rules(tmp_path):
    from datetime import date as D
    from zoneinfo import ZoneInfo
    from fundforge.config import Config
    from fundforge.execution.paper import PaperBroker
    from fundforge.ledger import replay
    from fundforge.storage import Store
    tz = ZoneInfo("Asia/Kolkata")
    mc = {"starting_capital": 10000, "cost_bps_per_side": 12, "flat_fee_per_sell": 16, "min_order_fee": 5, "fee_rules_from": "2026-12-23"}
    cfg, st = Config({"markets": {"NSE": mc}}), Store(tmp_path / "x.db")
    now = {"d": D(2026, 12, 22)}
    b = PaperBroker("NSE", st, 10000, 12, flat_fee_per_sell=16, terms=mc, today=lambda: now["d"], tz=tz)

    def trade(day, t, side, q, px):
        now["d"] = D.fromisoformat(day)
        r = b.place(t, side, q, px, f"{day}{t}{side}")
        st.record_order("NSE", t, side, q, r.avg_price, r.status, "", "paper", r.broker_id, f"{day}{t}{side}", ts=f"{day}T05:00:00+00:00")
    trade("2026-12-22", "A", "BUY", 10, 100); trade("2026-12-22", "A", "SELL", 10, 100)
    c1 = b.cash()
    trade("2026-12-23", "B", "BUY", 10, 100); trade("2026-12-23", "B", "SELL", 10, 100)
    c2 = b.cash()
    assert 10000 - c1 > 18 and 10 < c1 - c2 < 12                 # old rules: 16 + costs; new: 2 x minimum 5 + the price gap
    _, end = replay(st, cfg, "NSE", [D(2026, 12, 22), D(2026, 12, 23)], tz)
    assert abs(end - b.cash()) < 1e-6


def test_idle_cash_sweep_only_buys_and_keeps_the_buffer():
    from fundforge.strategy.portfolio import sweep_orders
    f = {"N": 1 / 3, "J": 1 / 3, "G": 1 / 3}
    px = {"N": 290.45, "J": 777.08, "G": 101.27}
    o = sweep_orders(f, 9938, 2488, px, {"X": 5}, 1, False, 0.36, 500)
    spent = sum(x.qty * x.ref_price for x in o)
    assert o and all(x.side == "BUY" and x.qty == int(x.qty) for x in o) and 1400 < spent <= 2488 - 0.05 * 9938
    full = {"N": 11, "J": 4, "G": 31}
    assert sum(x.qty * x.ref_price for x in sweep_orders(f, 10000, 520, px, full, 1, False, 0.36, 500)) == 0
    us = sweep_orders({"SPY": 1.0}, 200, 60, {"SPY": 730.0}, {"SPY": 0.19}, 1, True, 0.97, 10)
    assert len(us) == 1 and 0 < us[0].qty * 730 <= 50


def test_quick_swaps_are_blocked_only_when_the_fee_is_large(tmp_path):
    from datetime import date as D
    from types import SimpleNamespace as NS
    from zoneinfo import ZoneInfo
    from fundforge.engine import Engine
    from fundforge.storage import Store
    from fundforge.strategy.portfolio import PlannedOrder as O
    st = Store(tmp_path / "y.db")
    st.record_order("NSE", "NEW", "BUY", 1, 1800, "filled", "", "paper", "", "a", ts="2026-12-22T05:00:00+00:00")
    st.record_order("NSE", "OLD", "BUY", 1, 1800, "filled", "", "paper", "", "b", ts="2026-12-01T05:00:00+00:00")
    mk = NS(tz=ZoneInfo("Asia/Kolkata"), is_trading_day=lambda d: d.weekday() < 5)
    mc = {"cost_bps_per_side": 12, "flat_fee_per_sell": 16, "min_hold_days": 8}
    e = NS(cfg=NS(market=lambda m: mc), store=st, markets={"NSE": mk})
    e._trading_days_since = lambda *a: Engine._trading_days_since(e, *a)
    sells = [O("NEW", "SELL", 1, 1800, "exit"), O("OLD", "SELL", 1, 1800, "exit"), O("Z", "BUY", 1, 100, "new")]
    left = lambda day, bad=set(): [o.ticker for o in Engine.drop_wasteful_sells(e, "NSE", list(sells), day, bad)]
    assert left("2026-12-23") == ["OLD", "Z"]
    assert left("2026-12-23", {"NEW"}) == ["NEW", "OLD", "Z"]            # flagged as manipulated: sold anyway
    assert left("2027-01-06") == ["NEW", "OLD", "Z"]                      # the planned switch goes ahead
    mc["flat_fee_per_sell"] = 0                                          # cheap to sell (US): never blocked
    assert left("2026-12-23") == ["NEW", "OLD", "Z"]


def test_loss_lab_counts_losing_periods():
    from fundforge.backtest.loss_lab import after_bad_start, table, yearly_mix
    idx = pd.bdate_range("2010-01-01", periods=2000)
    up = pd.Series(100 * 1.0004 ** np.arange(2000), index=idx)
    assert all(lo == 0 for _, lo, _, _ in table(up))
    z = pd.Series(100 * np.exp(np.cumsum(np.random.default_rng(1).normal(0.0005, 0.01, 2000))), index=idx)
    t = {n: lo for n, lo, _, _ in table(z)}
    assert t["1 day"] > t["1 year"] and 0.4 < t["1 day"] < 0.55 and after_bad_start(z)[4] > 50
    mix = yearly_mix(pd.DataFrame({"a": up, "b": up}))
    assert abs(mix.iloc[-1] / mix.iloc[0] - up.iloc[-1] / up.iloc[0]) < 1e-9


def test_tomorrow_in_india_idle_cash_is_used_once_and_nothing_is_sold(tmp_path):
    from fundforge.engine import Engine
    cfg = Config.load("config/paper_3day.yaml", overrides={"data": {"provider": "synthetic"}, "db_path": str(tmp_path / "s.db")})
    cfg.set("markets.NSE.universe", "nse_large")
    e = Engine(cfg)
    b = e.broker("NSE")
    px = {"NIFTYBEES.NS": 290.45, "JUNIORBEES.NS": 777.08, "GOLDBEES.NS": 101.27, "TCS.NS": 500.0, "INFY.NS": 480.0}
    b.place("TCS.NS", "BUY", 8, 500.0, "x"); b.place("INFY.NS", "BUY", 7, 480.0, "y")          # ~Rs 7,360 in shares, ~2,600 idle
    build = e.pipe.build

    def cheap(m, end=None):
        st = build(m, end)
        for t, p in px.items():
            if t in st.panel["close"]:
                st.panel["close"].loc[st.panel["close"].index[-1], t] = p
        return st
    e.pipe.build = cheap
    e.pipe.provider.latest_prices = lambda ts: {t: px[t] for t in ts if t in px}
    before, cash = dict(b.positions()), b.cash()
    done = e.job_sweep("NSE")
    after = b.positions()
    assert done and all(after[t] == q for t, q in before.items()) and set(after) - set(before) <= {"NIFTYBEES.NS", "JUNIORBEES.NS", "GOLDBEES.NS"}
    assert (1 - cfg.get("risk.max_gross_exposure")) * 10000 - 1 < b.cash() < cash - 1200
    n = len(e.store.query_df("SELECT * FROM orders WHERE market='NSE' AND status='filled'"))
    e.job_sweep("NSE")                                                                            # again the same day: nothing new
    assert len(e.store.query_df("SELECT * FROM orders WHERE market='NSE' AND status='filled'")) == n
    # the clock: Wed 23 Dec 09:51 IST -> sweep is due, the fund switch is not
    e2 = Engine(Config.load("config/paper_3day.yaml", overrides={"data": {"provider": "synthetic"}, "db_path": str(tmp_path / "c.db")}))
    e2.store.kv_set("last_rebalance:NSE", "2026-12-22"); e2.store.kv_set("last_rebalance:HK", "2026-12-22")
    e2.store.kv_set("last_rebalance:US", "2026-12-22"); e2.store.kv_set("forced_rebalance:US", "funds-1")
    names = {j for j, _ in e2.due_jobs(datetime(2026, 12, 23, 4, 21, tzinfo=timezone.utc))}
    assert "sweep:NSE" in names and "rebalance:NSE" not in names and "sweep:HK" not in names and "sweep:US" not in names
    names = {j for j, _ in e2.due_jobs(datetime(2027, 1, 6, 4, 21, tzinfo=timezone.utc))}
    assert "rebalance:NSE" in names


def test_a_download_with_missing_days_never_deletes_newer_prices():
    from fundforge.data.prices import YFinanceProvider as Y
    old = _bars([100, 101, 102, 103, 104, 105], "2026-12-22")
    new = _bars([49.0, 50.0, 50.5], "2026-12-17")                          # longer history asked, but it stops on the 17th
    new.index = [old.index[0] - pd.Timedelta(days=1), old.index[0], old.index[1]]
    j, ratio = Y._join(old, new)
    assert abs(ratio - 0.5) < 1e-9 and list(j.index) == [new.index[0], *old.index[:-1]]     # today's half-day bar is not kept
    assert abs(j["close"].iloc[-1] - 52.0) < 1e-9


def test_real_money_layer_plans_and_checks_but_never_sends(tmp_path):
    from datetime import datetime as DT, timedelta as TD
    from fundforge.execution.base import Broker, OrderResult
    from fundforge.real import BROKERS, AskFirst, Limits, Slip, buy_plan, check, transfer_needed, yearly_cost
    now = DT(2027, 1, 6, 11, 0)
    f = {"NIFTYBEES.NS": 1 / 3, "JUNIORBEES.NS": 1 / 3, "GOLDBEES.NS": 1 / 3}
    live = {"NIFTYBEES.NS": 290.45, "JUNIORBEES.NS": 777.08, "GOLDBEES.NS": 101.27}
    sl = buy_plan(10000, live, f, now=now)
    spent = sum(s.money for s in sl)
    assert len(sl) == 3 and 9300 < spent <= 10000 and all(s.units == int(s.units) and s.limit >= s.live for s in sl)
    have = 0.0
    for s in sl:
        assert check(s, Limits(), now, have) == []
        have += s.money
    need = transfer_needed(sl)
    assert spent < need <= spent + 80 and need % 50 == 0 and transfer_needed(sl, at_broker=need) == 0
    ok = Slip("NIFTYBEES.NS", "BUY", 5, 291.0, 290.45, now)
    L = Limits()
    bad = lambda x, **k: check(x, k.pop("lim", L), k.pop("at", now), **k)
    assert bad(ok) == []
    assert bad(Slip("RELIANCE.NS", "BUY", 1, 1500, 1500, now)) and bad(Slip("JSWSTEEL.NS", "BUY", 1, 900, 900, now))
    assert bad(Slip("NIFTYBEES.NS", "BUY", 5, 300.0, 290.45, now))                    # limit too high
    assert bad(Slip("NIFTYBEES.NS", "BUY", 20, 291.0, 290.45, now))                   # above one order's limit
    assert bad(ok, in_funds=9000) and bad(ok, orders_today=3) and bad(ok, lim=Limits(stop=True))
    assert bad(ok, at=now + TD(minutes=45)) and bad(ok, at=DT(2027, 1, 6, 9, 16)) and bad(ok, at=DT(2027, 1, 9, 11, 0))
    assert bad(Slip("NIFTYBEES.NS", "SELL", 5, 290.0, 290.45, now), held=2)

    class Real(Broker):
        name, sent = "fake", []
        def cash(self): return 5000.0
        def positions(self): return {}
        def place(self, *a): self.sent.append(a); return OrderResult(True, "submitted")
    r, told = Real("NSE"), []
    a = AskFirst(r, tmp_path / "real", notify=told.append)
    out = a.place("NIFTYBEES.NS", "BUY", 5, 290.45, "x")
    assert not out.ok and out.status == "waiting for you" and r.sent == [] and "waiting for you" in told[0] and a.cash() == 5000
    assert (tmp_path / "real" / "slips.json").exists()
    assert yearly_cost("Zerodha", 10000)[0] < yearly_cost("Upstox", 10000)[0] and set(BROKERS) >= {"Zerodha", "Dhan", "Groww"}


def test_live_mode_always_goes_through_ask_first(tmp_path, monkeypatch):
    from fundforge.engine import Engine
    from fundforge.execution.base import Broker
    from fundforge.real import AskFirst
    cfg = Config.load("config/paper_3day.yaml", overrides={"data": {"provider": "synthetic"}, "db_path": str(tmp_path / "l.db")})
    e = Engine(cfg)
    e.mode = "live"
    cfg.set("markets.NSE.broker", "openalgo")
    import pytest
    with pytest.raises(RuntimeError):                                  # still locked: no phrase, no track record
        e.broker("NSE")
    monkeypatch.setenv("OPENALGO_API_KEY", "x")
    e.live_allowed = lambda: (True, "")                                # even if every lock were opened...
    b = e.broker("NSE")
    assert isinstance(b, AskFirst)                                     # ...an order is only a slip


def test_idle_news_money_waits_in_the_index_fund_and_pays_for_trades(tmp_path, monkeypatch):
    from datetime import time as dtime
    from fundforge.events.live import EventTrader
    cfg = Config.load("config/paper_3day.yaml", overrides={
        "db_path": str(tmp_path / "m.db"), "report_path": str(tmp_path / "r" / "x.html"),
        "data": {"cache_dir": str(tmp_path / "cache"), "provider": "synthetic"},
        "events": {"db_path": str(tmp_path / "ev.db"), "park_from": "2000-01-01"}})
    from fundforge.data import lots as L
    monkeypatch.setitem(L._MEM, str(cfg.resolve(cfg.get("data.cache_dir")).parent), {"3115.HK": 100})
    monkeypatch.setattr("fundforge.events.live.lots_for", lambda c, m: L.Lots(1, {"3115.HK": 100}))
    cfg.set("events.markets.NSE.enabled", True)
    tr = EventTrader(cfg)
    px = {"NIFTYBEES.NS": 290.0, "SPY": 728.0, "3115.HK": 82.0, "TCS.NS": 100.0}
    monkeypatch.setattr(tr, "_price", lambda t: px[t])
    idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=30)
    flat = pd.DataFrame({"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 5e6}, index=idx)
    monkeypatch.setattr(tr.prov, "history", lambda ts, start, end=None: {t: flat for t in ts})
    for m in ("NSE", "US", "HK"):
        tr.park(m); tr.park(m)                                          # once a day only
    b = tr.brokers
    assert b["NSE"].positions() == {"NIFTYBEES.NS": 33.0} and 0 < b["NSE"].cash() < 600
    assert b["HK"].positions() == {"3115.HK": 100.0} and b["HK"].cash() > 1700
    assert abs(b["US"].positions()["SPY"] * 728 / 200 - 0.98) < 0.01 and b["US"].cash() > 0
    tr.buy("NSE", {"ticker": "TCS.NS", "kind": "panic_dip", "headline": "fell 18% vs the index", "hold": 5})
    pos = b["NSE"].positions()                                          # sold just enough of the fund for the trade
    assert 23 <= pos["TCS.NS"] <= 25 and 25 <= pos["NIFTYBEES.NS"] < 33 and b["NSE"].cash() >= 0
    assert "NIFTYBEES.NS" not in tr._kv("held:NSE")                     # the fund is never sold by the 3-day rule
    # off before its start date
    cfg.set("events.park_from", "2999-01-01"); cfg.set("events.db_path", str(tmp_path / "ev2.db"))
    cfg.set("events.markets.NSE.enabled", True)
    t2 = EventTrader(cfg); monkeypatch.setattr(t2, "_price", lambda t: px[t]); t2.park("NSE")
    assert not t2.brokers["NSE"].positions()


def test_gap_to_the_index_is_split_into_idle_money_costs_and_picks():
    from fundforge.mistakes import split_gap
    g = split_gap([(100.0, 100.0, 102.0), (100.0, 100.0, 104.04)], 100.0, 100.0, 0.0)     # all cash while the index rose 2% twice
    assert abs(g["gap"] + 4.04) < 1e-9 and abs(g["idle"] + 4.0) < 1e-9 and abs(g["picks"]) < 0.05
    g = split_gap([(103.0, 0.0, 102.0)], 100.0, 100.0, 0.5)                               # half the day in cash on average
    assert abs(g["profit"] - 3) < 1e-9 and abs(g["gap"] - 1) < 1e-9 and abs(g["idle"] + 1.0) < 1e-9
    assert abs(g["idle"] + g["costs"] + g["picks"] - g["gap"]) < 1e-9


def test_side_test_survives_a_share_split():
    from fundforge.engine import Engine
    idx = pd.bdate_range("2026-12-21", periods=3)
    h = pd.DataFrame({"A": [2830.0, 2736.75, 2800.0], "B": [100.0, 100.0, 110.0]}, index=idx)     # history already divided by 20
    rec = {"since": "2026-12-22", "month": "2026-12", "entry": {"A": 54735.0, "B": 100.0}}
    assert abs(Engine._shadow_ret(rec, h.iloc[-1], h) - ((2800 / 2736.75 - 1) + 0.10) / 2) < 1e-9


def test_automatic_plan_split_buys_whole_units_of_every_fund():
    from fundforge.real import sip_least, sip_split
    live = {"NIFTYBEES.NS": 290.4, "JUNIORBEES.NS": 776.0, "GOLDBEES.NS": 101.2}
    u, rest = sip_split(2500, live)
    assert u == {"NIFTYBEES.NS": 2, "JUNIORBEES.NS": 1, "GOLDBEES.NS": 8} and abs(rest - (2500 - 580.8 - 776 - 809.6)) < 1e-6
    least = sip_least(live)
    assert least <= 2500 and all(n >= 1 for n in sip_split(least, live)[0].values())
    assert min(sip_split(1300, live)[0].values()) == 0                 # too small: no Next 50 unit


class _Alpaca:
    """A pretend Alpaca: keeps its own order list, like the real one."""
    def __init__(s, cash=100_000.0, px=728.0, status="filled"):
        s.c, s.px, s.st, s.o, s.day, s.up = cash, px, status, [], "2026-12-24", True
    def account(s): return {"status": "ACTIVE", "cash": str(s.c), "non_marginable_buying_power": str(s.c)}
    def clock(s): return {"timestamp": f"{s.day}T10:12:00.123456789-05:00", "is_open": s.up}
    def orders(s): return [dict(x) for x in s.o]
    def price(s): return {"p": s.px, "t": f"{s.day}T15:11:58.1Z"}
    def buy(s, dollars, cid):
        assert cid not in [x["client_order_id"] for x in s.o]
        ok = s.st == "filled"; q = dollars / s.px if ok else 0
        s.c -= dollars if ok else 0
        s.o.append({"client_order_id": cid, "status": s.st, "filled_qty": str(q), "filled_avg_price": str(s.px) if ok else None})


def test_us_pot_practice_buys_alone_and_counts_clean_days(tmp_path):
    from fundforge.us_pot import main
    a, kw = _Alpaca(), dict(home=tmp_path, out=tmp_path / "f.txt", wait=lambda *_: None)
    a.up = False; main("practice", api=a, **kw); assert not a.o                       # market closed
    a.up = True
    for d in ("24", "24", "28", "29", "30", "31"):                                    # twice on the first day
        a.day = "2026-12-" + d; main("practice", api=a, **kw)
    assert len(a.o) == 1 and 92 < 100_000 - a.c <= 93.23
    assert "clean practice days: 5 of 5" in (tmp_path / "f.txt").read_text()


def test_us_pot_real_money_stays_inside_the_limit_and_switches_itself_off(tmp_path):
    from fundforge.us_pot import Api, main
    kw = dict(home=tmp_path, wait=lambda *_: None)
    (tmp_path / "limit").write_text("100")
    a = _Alpaca(cash=60.0)                                                            # less cash than the limit: only cash is used
    main("real", api=a, **kw); assert len(a.o) == 1 and 0 < a.c < 1
    a.c, a.day = 500.0, "2026-12-28"                                                  # he adds money: still never above the limit
    main("real", api=a, **kw); a.day = "2026-12-29"; main("real", api=a, **kw)
    spent = sum(float(x["filled_qty"]) * float(x["filled_avg_price"]) for x in a.o)
    assert len(a.o) == 2 and 98 < spent <= 100
    (tmp_path / "us_pot.json").unlink(); a.day = "2026-12-30"; main("real", api=a, **kw); assert len(a.o) == 2      # lost file: no double buy
    b = _Alpaca(cash=90.0, status="rejected"); main("real", api=b, **kw)
    assert (tmp_path / "OFF").exists() and len(b.o) == 1
    b.st, b.day = "filled", "2026-12-31"; main("real", api=b, **kw); assert len(b.o) == 1                             # stays off
    for mode, key in (("real", "PK123"), ("practice", "AK123")):
        try: Api(mode, key, "x"); assert False
        except RuntimeError: pass


def test_us_pot_no_order_on_an_old_price_or_a_blocked_account(tmp_path):
    from fundforge.us_pot import look
    a = _Alpaca(); a.price = lambda: {"p": 728.0, "t": "2026-12-24T13:00:00Z"}
    say, bad, _ = look(a, 93.23, "practice", lambda *_: None); assert not a.o and "old" in say[0]
    b = _Alpaca(); b.account = lambda: {"status": "ACTIVE", "cash": "100", "trading_blocked": True}
    assert look(b, 93.23, "practice", lambda *_: None)[1] and not b.o


class _Kite:
    """A pretend Zerodha: today's orders vanish overnight and become holdings, like the real one."""
    def __init__(s, cash=10_000.0, refuse=False): s.c, s.o, s.h, s.px, s.refuse, s.out = cash, [], {}, dict(NIFTYBEES=290.4, JUNIORBEES=778.2, GOLDBEES=101.7), refuse, False
    def __call__(s, mode, key, token=""): return s
    def session(s, rt, secret): return {"user_id": "AB1234", "access_token": "tok" + rt}
    def orders(s):
        from fundforge.zerodha_pot import LoggedOut
        if s.out: raise LoggedOut
        return [dict(x) for x in s.o]
    def holdings(s): return [dict(tradingsymbol=f, quantity=0, t1_quantity=n, average_price=c / n) for f, (n, c) in s.h.items()]
    def positions(s): return [dict(tradingsymbol=o["tradingsymbol"], product="CNC", quantity=o["filled_quantity"], average_price=o["price"]) for o in s.o if o["filled_quantity"]]
    def cash(s): return s.c
    def buy(s, f, n, lim):
        assert f in s.px and n == int(n) > 0 and lim <= s.px[f] * 1.0031
        ok = not s.refuse; s.c -= n * s.px[f] if ok else 0
        s.o.append(dict(tradingsymbol=f, tag="FFZ" + f[:9], quantity=n, filled_quantity=n if ok else 0, price=s.px[f], status="COMPLETE" if ok else "REJECTED", status_message="no"))
    def night(s):
        for o in s.o:
            u, c = s.h.get(o["tradingsymbol"], (0, 0.0)); s.h[o["tradingsymbol"]] = (u + o["filled_quantity"], c + o["filled_quantity"] * o["price"])
        s.o = []


def test_zerodha_pot_buys_three_funds_inside_the_limit_and_only_after_his_login(tmp_path):
    from fundforge.zerodha_pot import IST, login, main
    (tmp_path / "zerodha.env").write_text("KITE_KEY=k\nKITE_SECRET=s\nKITE_USER=AB1234\n"); (tmp_path / "limit").write_text("10000")
    k, day = _Kite(cash=15_000.0), lambda d, h=11: datetime(2026, 12, d, h, 0, tzinfo=IST)
    go = lambda now: main("real", etc=tmp_path, home=tmp_path, kite=k, now=now, prices=lambda n: (k.px, True), wait=lambda *_: None)
    enter = lambda now, a="http://127.0.0.1/?request_token=abc&status=success": login("real", etc=tmp_path, home=tmp_path, ask=lambda *_: a, kite=k, now=now)
    go(day(28)); assert not k.o                                                     # no login: nothing
    assert not enter(day(28), "http://127.0.0.1/?status=cancelled") and enter(day(28))
    assert oct((tmp_path / "token").stat().st_mode)[-3:] == "600"
    go(day(28, 8)); assert not k.o                                                  # before the market opens
    go(day(28)); go(day(28, 12)); assert [o["quantity"] for o in k.o] == [1, 1, 1]  # first round: one each, once a day
    k.night(); go(day(29)); assert not k.o                                          # yesterday's login has ended
    enter(day(29)); go(day(29)); k.night()
    paid = sum(c for _, c in k.h.values()); val = {f: n * k.px[f] for f, (n, _) in k.h.items()}
    assert 9_000 < paid <= 10_000 and max(val.values()) <= 4_000 and min(val.values()) > 2_500
    n = dict(k.h); enter(day(30)); go(day(30)); assert not k.o and k.h == n         # money left at the broker, but the limit is reached
    k.out = True; go(day(30)); assert not (tmp_path / "OFF").exists()               # logged out is not a problem
    r = _Kite(refuse=True); main("real", etc=tmp_path, home=tmp_path, kite=r, now=day(30), prices=lambda n: (r.px, True), wait=lambda *_: None)
    assert (tmp_path / "OFF").exists() and len(r.o) == 3
    r.o = []; main("real", etc=tmp_path, home=tmp_path, kite=r, now=day(30), prices=lambda n: (r.px, True), wait=lambda *_: None); assert not r.o


def test_zerodha_check_places_nothing_and_counts_days(tmp_path):
    from fundforge.zerodha_pot import IST, check
    px = dict(NIFTYBEES=290.4, JUNIORBEES=778.2, GOLDBEES=101.7)
    for d, h, fresh in ((24, 11, True), (24, 13, True), (25, 11, False), (28, 20, True), (28, 11, True)):
        check(tmp_path, tmp_path / "c.txt", datetime(2026, 12, d, h, tzinfo=IST), lambda n: (px, fresh))
    assert "clean check days: 2 of 3" in (tmp_path / "c.txt").read_text()
    check(tmp_path, tmp_path / "c.txt", datetime(2026, 12, 29, 11, tzinfo=IST), lambda n: 1 / 0)
    assert "clean check days: 0 of 3" in (tmp_path / "c.txt").read_text()


def _qbars(paths, m="US", bar=5, start=(2026, 11, 2)):
    """Yahoo-shaped answer from a list of daily close paths."""
    from datetime import timedelta
    from zoneinfo import ZoneInfo
    from fundforge.quick import MARKETS
    k, d, ts, q = MARKETS[m], datetime(*start, tzinfo=ZoneInfo(MARKETS[m]["tz"])), [], dict(open=[], high=[], low=[], close=[], volume=[])
    for path in paths:
        while d.weekday() > 4: d += timedelta(days=1)
        prev = path[0]
        for i, c in enumerate(path[1:]):
            ts.append(int((d + timedelta(minutes=k["open"] + i * bar)).timestamp()))
            for key, v in zip(q, (prev, max(prev, c), min(prev, c), c, 1000)): q[key].append(v)
            prev = c
        d += timedelta(days=1)
    return {"timestamp": ts, "indicators": {"quote": [q]}, "meta": {}}


def test_quick_rules_never_look_ahead_and_costs_are_paid(tmp_path, monkeypatch):
    import random
    import fundforge.quick as Q
    monkeypatch.setattr(Q, "MORE", {"US": ["AAPL", "MSFT", "NVDA"], "INDIA": ["TCS.NS", "M&M.NS"]})
    from fundforge.quick import RULES, day_result, lab, prepare, round_trip, to_days
    rnd = random.Random(3); p, paths = 100.0, []
    for _ in range(40):
        path = [p]
        for _ in range(78): path.append(path[-1] * (1 + rnd.gauss(0, 0.001)))
        paths.append(path); p = path[-1]
    days = to_days(_qbars(paths), "US")
    full = prepare(days)
    d = sorted(days)[-1]
    for i in (10, 40, 70):                                              # the same decision with and without the later bars
        cut = prepare({**days, d: days[d][:i + 1]})
        for n, r in RULES.items():
            for on in (False, True): assert r(cut[-1], i, on, 1, 5, 960) == r(full[-1], i, on, 1, 5, 960), n
    assert 0.0002 < round_trip("US") < 0.0006 and 0.0010 < round_trip("INDIA") < 0.0018
    up = prepare(to_days(_qbars([[100] * 79] * 10 + [[100 * 1.001 ** i for i in range(79)]]), "US"))[-1]
    g, n = day_result(RULES["breakout of first 30 min"], up, 5, 960, 0); assert n == 1 and 0.06 < g < 0.08
    minute = [[100 * (1 + 0.0005 * (i % 2)) for i in range(301)]] * 4                                 # up, down, up, down
    lab(lambda s, rng, bar=5: _qbars(minute if bar == 1 else [x[::12] + [x[-1]] for x in paths] if bar == 60 else paths, "US" if "." not in s else "INDIA", bar),
        tmp_path / "l.txt", tmp_path / "r.json", lambda *_: None)
    assert set(json.loads((tmp_path / "r.json").read_text())) == {"US", "INDIA", "US busiest", "INDIA busiest", "US fast", "INDIA fast"}
    text = (tmp_path / "l.txt").read_text(); assert "only at night" in text
    assert json.loads((tmp_path / "r.json").read_text())["US fast"] == "against the last minute" and "150" in text      # it buys every second minute


def test_quick_trader_sells_before_the_close_and_adds_up():
    from fundforge.quick import RULES, Pot, prepare, step, to_days
    flat, rise = [[100.0] * 79] * 12, [100 * 1.001 ** i for i in range(79)]
    hist = lambda i: {"SPY": prepare(to_days(_qbars(flat + [rise[:i + 2]]), "US")), "QQQ": prepare(to_days(_qbars(flat + [[100.0] * (i + 2)]), "US"))}
    st = {}; pot, rule = Pot("US", st), RULES["breakout of first 30 min"]
    for i in range(3, 78):
        px = {"SPY": rise[i + 1], "QQQ": 100.0}; step(pot, rule, hist(i), px, 570 + 5 * (i + 1), "x")
        assert pot.s["cash"] >= 0
    tr = pot.s["trades"]
    assert [t["side"] for t in tr] == ["BUY", "SELL"] and tr[0]["share"] == "SPY" and tr[1]["why"] == "market closing" and not pot.s["share"]
    assert abs(pot.s["cash"] - 100 - tr[1]["made"]) < 1e-9 and tr[1]["made"] > 5
    import fundforge.quick as Q, inspect
    assert "alpaca.markets" not in inspect.getsource(Q) and "kite.trade" not in inspect.getsource(Q)


def test_busiest_shares_choice_stop_and_money(tmp_path):
    from fundforge.quick import BUSY, BusyPot, busiest, busy_trade, known, prepare, to_days
    day = lambda *c: [(570 + 5 * i, c[i], max(c[i], c[i + 1]), min(c[i], c[i + 1]), c[i + 1], 1000) for i in range(len(c) - 1)]
    calm = {f"2026-11-{d:02d}": day(100, 101, 100, 101, 100) for d in range(2, 20)}
    usual = known(prepare(calm)); assert usual[0] == 1000 and 0.9 < usual[1] < 1.1
    assert known(prepare(dict(list(calm.items())[:8]))) is None                                       # too few days: not chosen
    first = {"A": (100, 102, 99, 101, 5000), "B": (100, 101, 99, 99.5, 9000), "C": (100, 101, 99, 100.5, 1200), "D": (100, 101, 99, 101, 3000)}
    u = dict.fromkeys("ABCD", usual)
    assert busiest(first, u, 3, False, False) == ["A", "D"] and busiest(first, u, 1, False, False) == ["A"] and busiest(first, u, 3, True, False) == []
    up = prepare({"d": day(100, 101, 100.5, 102, 103, 104, 105)})[0]                                 # breaks 101 in bar 3, buys the next open
    assert abs(busy_trade(up, None, 1.0, 960) - (105 / 102 - 1)) < 1e-9
    down = prepare({"d": day(100, 101, 100.5, 102, 101.95, 101.5, 106)})[0]
    assert abs(busy_trade(down, "atr", 1.0, 960) - (101.9 / 102 - 1)) < 1e-9                          # stop 0.1 below, gone before the rise
    assert busy_trade(prepare({"d": day(100, 101, 100.5, 100.9)})[0], None, 1.0, 960) is None
    rule = "3 busiest, tight stop"; st = {}; p = BusyPot("US", st); p.choose("d", first, u, rule, True)
    assert set(st["US busiest"]["watch"]) == {"A", "D"}
    b = [(570, 100, 102, 99, 101, 5000), (575, 101, 103, 101, 102.5, 100)]
    p.step(rule, {"A": b, "D": b[:1]}, {"A": 102.6, "D": 101}, 580, "t1"); assert list(p.s["hold"]) == ["A"] and list(p.s["watch"]) == ["D"]
    assert 33 < p.s["hold"]["A"]["cost"] < 33.4
    late = [(570, 100, 101, 99, 100.5, 9), (575, 101, 103, 101, 102.5, 9), (580, 102, 103, 101, 102.6, 9)]
    p.step(rule, {"A": b, "D": late}, {"A": 102.6, "D": 102.6}, 585, "t2"); assert not p.s["watch"] and list(p.s["hold"]) == ["A"]    # an old breakout is not chased
    p.step(rule, {}, {"A": 102.0}, 590, "t3"); assert not p.s["hold"] and p.s["trades"][-1]["why"] == "stop"
    assert abs(p.s["cash"] - 100 - p.s["trades"][-1]["made"]) < 1e-9 and p.s["trades"][-1]["made"] < 0
    from fundforge.quick import opening
    three = [(555, 100, 103, 99, 102, 0), (560, 102, 104, 101, 103, 50), (565, 103, 105, 98, 104, 70), (570, 104, 106, 104, 105, 9)]
    assert opening(three, "INDIA") == [(555, 100, 105, 98, 104, 120), three[3]] and opening(three[:2], "INDIA") == three[:2]


def test_fast_pot_trades_every_minute_and_counts():
    from fundforge.quick import FAST, Pot, prepare, step, to_days
    path = [100 * (1 + 0.001 * (i % 2)) for i in range(61)]
    st = {}; p = Pot("US", st, "US fast")
    for i in range(1, 60):
        x = prepare(to_days(_qbars([path[:i + 1]], "US", 1), "US", 1), 1)
        step(p, FAST["against the last minute"], {"SPY": x}, {"SPY": path[i]}, 570 + i, "t", 1)
    assert p.s["n"] >= 25 and p.s["n"] == sum(t["side"] == "SELL" for t in p.s["trades"]) and p.s["fees"] == pytest.approx(0.02 * p.s["n"])
    assert Pot("US", st, "US fast").s["n"] == p.s["n"] and list(st) == ["US fast"]


def test_why_lab_finds_a_planted_gap_pattern_and_nothing_in_noise():
    from fundforge.backtest.why_lab import cost, exits, gaps, holding
    rng = np.random.default_rng(1); T, N = 1500, 60
    nt = np.where(rng.random((T, N)) < .02, rng.normal(0, .05, (T, N)), rng.normal(.0005, .008, (T, N))); dy = rng.normal(0, .015, (T, N))
    dy = np.where(nt < -.05, dy + .02, dy)                                        # a fall of 5% at the open comes back 2% by the close
    c = 100 * np.cumprod((1 + nt) * (1 + dy), 0); o = np.vstack([np.full((1, N), 100.), c[:-1]]) * (1 + nt); el = np.ones((T, N), bool)
    L = []; gaps(o, c, el, "NSE", L, None); row = lambda s: next(x for x in L if s in x)
    assert float(row("5% or more down").split("%")[1].split()[-1]) > 1.2 and float(row("biggest falls, 5%+").split()[-2]) > 3
    assert float(row("buy yesterday's 3 worst").split()[-2]) < 0                  # nothing there, so costs lose money
    L = []; holding(o, c, el, "US", L); assert abs(float(next(x for x in L if x.strip().startswith("1 week")).split("%")[1])) < .3
    L = []; exits(o, np.maximum(o, c) * 1.002, np.minimum(o, c) * .998, c, el, "US", L); assert "stop at -2%" in "".join(L) and "failed" not in "".join(L)
    assert cost("NSE", False, 3333) > cost("NSE", False, 33333) > cost("NSE", True, 33333) > cost("US", True, 100) > 0


def test_server_timetable_is_in_india_time():
    """The server clock is India time. Each timed check must fall inside the hours it is meant for."""
    import re
    from pathlib import Path
    hook = Path("deploy/server_hook.sh").read_text()

    def hours(pattern, text):
        out = []
        for mi, hrs in re.findall(r"(?m)(?:^|')(\d+) ([\d,-]+) \* \* [\d,-]+ \w+ [^\n]*?" + pattern, text):
            for part in hrs.split(","):
                a, _, b = part.partition("-")
                out += [h + int(mi) / 60 for h in range(int(a), int(b or a) + 1)]
        return out
    early, final = hours(r"ipo-desk --early", hook), hours(r"ipo-desk > ", hook)
    assert len(early) == 1 and 14 <= early[0] < 15 and len(final) == 1 and 16 <= final[0] < 17
    for t in hours(r"zerodha_pot.py check", hook) + hours(r"zerodha_pot.py real", Path("deploy/fundforge-zerodha").read_text()):
        assert 9 + 25 / 60 <= t <= 15 + 10 / 60
    for text, pat in ((hook, "fundforge-foreign"), (Path("deploy/fundforge-real").read_text(), "us_pot.py real")):
        t = hours(pat, text)
        assert any(20 < x < 24 for x in t) and any(x < 2 for x in t) and not any(3 < x < 19 for x in t)
    assert "set-timezone Asia/Kolkata" in hook


def test_movers_lists_a_take_off_once_and_never_buys():
    """The Xerox case of 16-24 Dec 2026 (real prices) must be listed; quiet shares, thin shares and JSW must not."""
    from datetime import datetime
    from fundforge import movers as M
    idx = pd.bdate_range(end="2026-12-24", periods=40)
    xc = [.80] * 33 + [.55, .7199, .75, 1.07, 1.25, 1.165, 1.31]
    xv = [9e6] * 33 + [12.2e6, 15.6e6, 12.5e6, 37.8e6, 76.3e6, 42e6, 44e6]

    def bars(c, v): return pd.DataFrame({"open": c, "high": c, "low": c, "close": c, "volume": v}, index=idx)
    px = {"XRX": bars(xc, xv), "QUIET": bars([10.0] * 40, [1e6] * 40), "THIN": bars(xc, [x / 1e4 for x in xv]), "LOWVOL": bars(xc, [5e7] * 40), "JSWX": bars(xc, xv)}
    book, names = [], {k: k for k in px}
    assert [b["ticker"] for b in M.update("US", book, names, px, news=lambda n, m: "XRX: paper is back")] == ["XRX"]
    assert abs(book[0]["rise"] - (1.31 / .7199 - 1)) < 1e-9 and book[0]["busy"] > 8
    assert M.update("US", book, names, px, news=lambda n, m: "") == []                      # listed once, not every day
    later = {"XRX": pd.concat([px["XRX"], pd.DataFrame({"open": .9, "high": 1.0, "low": .8, "close": .9, "volume": 1e7}, index=[pd.Timestamp("2026-12-28")])])}
    M.update("US", book, {}, later)
    assert book[0]["now"] == .9
    txt = M.render(book, [], datetime(2026, 12, 28))
    assert "XRX" in txt and "India: none so far" in txt and "paper is back" in txt
    src = open("fundforge/movers.py").read()
    assert ".place(" not in src and "broker" not in src.lower()
    c = np.array(xc)[:, None] * np.ones((1, 2)); v = np.array(xv)[:, None] * np.array([[1, 1e-6]])
    assert [s for _, s in M.cases(c, c, v, .40, 5e6)] == [0]


def test_half_days_close_early():
    """US 24 Dec 2026 closed at 1 pm and Hong Kong 31 Dec closes at noon: nothing may be traded or left open after that."""
    pytest.importorskip("exchange_calendars")
    from datetime import date as D, time as T, timedelta
    from fundforge import quick as Q
    from fundforge.markets import Market
    us = Market.from_config("US", dict(timezone="America/New_York", open="09:30", close="16:00", calendar="XNYS"))
    hk = Market.from_config("HK", dict(timezone="Asia/Hong_Kong", open="09:30", close="16:00", calendar="XHKG"))
    assert us.close_on(D(2026, 12, 24)) == T(13) and us.close_on(D(2026, 12, 28)) == T(16)
    assert hk.close_on(D(2026, 12, 31)) == T(12) and hk.close_on(D(2026, 12, 29)) == T(16)
    at = lambda h: us.local_dt(D(2026, 12, 24), T(h))
    assert us.is_open(at(12)) and not us.is_open(at(14)) and us.last_completed_session(at(14)) == D(2026, 12, 24)
    assert Q.close_today("US", D(2026, 12, 24)) == 780 and Q.close_today("US", D(2026, 12, 28)) == 960
    assert Q.close_today("INDIA", D(2026, 12, 28)) == 915
    d = D(2024, 1, 1)
    while d < D(2027, 12, 1):                                                  # the plain rule agrees with the exchange calendar
        if us.is_trading_day(d): assert Q.close_today("US", d) == us.close_on(d).hour * 60, d
        d += timedelta(days=1)


def test_news_pot_keeps_its_fund_when_the_share_is_too_dear(tmp_path):
    """28 Dec 2026, Hong Kong: the fund was sold to pay for a share whose smallest block costs more than the pot may spend."""
    src = open("fundforge/events/live.py").read()
    b = src[src.index("    def buy(self"):src.index("    # ------------------------------------------------------------ idle money")]
    assert b.index("units(want) <= 0") < b.index("self.unpark(")


def test_hong_kong_close_is_read_after_the_closing_auction(tmp_path):
    """24 and 28 Dec 2026: read 20 minutes after the close, Hong Kong's prices were not final yet."""
    import os
    from datetime import datetime, timedelta
    from fundforge.data import prices as pr
    from fundforge.markets import Market
    mk = lambda tz: Market.from_config("X", dict(timezone=tz)).final_after
    assert mk("Asia/Hong_Kong") == 50 and mk("Asia/Kolkata") == 20 and mk("America/New_York") == 20
    p = pr.YFinanceProvider(tmp_path)
    for t, ok in (("0939.HK", False), ("AAA.NS", True)):
        closed = pr.last_close_moment(t)
        df = pd.DataFrame({k: 1.0 for k in pr.COLS}, index=[pd.Timestamp(closed.date())])
        p._save(t, df); at = (closed + timedelta(minutes=20)).timestamp(); os.utime(p._cache_path(t), (at, at))
        assert p._up_to_date(t, df, closed.date() + timedelta(days=5)) is ok, t


def test_india_knows_its_2027_holidays():
    """The calendar package ends for India on 31 Dec 2026: without the exchange's own list every weekday of 2027 looked open."""
    from datetime import date
    from fundforge.markets import NSE_CLOSED, Market
    nse = Market.from_config("NSE", dict(timezone="Asia/Kolkata", open="09:15", close="15:30", calendar="XBOM"))
    hk = Market.from_config("HK", dict(timezone="Asia/Hong_Kong", calendar="XHKG"))
    assert len(NSE_CLOSED) == 10 and all(d.weekday() < 5 and not nse.is_trading_day(d) for d in NSE_CLOSED)
    for d in (date(2026, 12, 31), date(2027, 1, 1), date(2027, 1, 6), date(2027, 1, 27)):
        assert nse.is_trading_day(d) and str(nse.close_on(d)) == "15:30:00", d
    assert not nse.is_trading_day(date(2026, 12, 25)) and hk.is_trading_day(date(2027, 1, 26))
