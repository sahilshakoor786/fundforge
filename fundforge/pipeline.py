"""The shared brain: data -> features -> ML scores -> surveillance -> targets.

Both the backtester and the live/paper engine call the same `compute_targets`,
so what you test is what runs.
"""
from __future__ import annotations

import math

import logging
from dataclasses import dataclass, field
from datetime import date, timedelta

import numpy as np
import pandas as pd

from .config import Config
from .data.prices import PriceProvider, SyntheticProvider, YFinanceProvider, to_panel
from .data.universe import get_universe
from .features.sentiment import daily_news_features
from .features.technical import compute_features, stack_features
from .models.ranker import make_labels
from .models.regime import regime_exposure
from .storage import Store
from .strategy.portfolio import combine_signals, select_and_weight
from .surveillance.manipulation import banned_set, explain, manipulation_scores

log = logging.getLogger(__name__)


def make_provider(cfg: Config) -> PriceProvider:
    kind = cfg.get("data.provider", "yfinance")
    if kind == "synthetic":
        return SyntheticProvider(seed=int(cfg.get("data.synthetic_seed", 7)),
                                 years=int(cfg.get("data.history_years", 6)))
    return YFinanceProvider(cfg.resolve(cfg.get("data.cache_dir", "data/cache")))


FUND_NAMES = {"SPY": "S&P 500 fund", "NIFTYBEES.NS": "NIFTY 50 fund", "JUNIORBEES.NS": "NIFTY Next 50 fund",
              "GOLDBEES.NS": "Gold fund", "2800.HK": "Hang Seng fund",
              "3115.HK": "Hang Seng fund (iShares)"}


@dataclass
class MarketState:
    market: str
    names: dict[str, str]
    panel: dict[str, pd.DataFrame]
    bench: pd.Series
    feats: dict[str, pd.DataFrame]
    X: pd.DataFrame
    y_rank: pd.Series
    y_excess: pd.Series
    news: dict[str, pd.DataFrame]
    manip: pd.DataFrame
    manip_comps: dict[str, pd.DataFrame]
    exposure: pd.Series
    regime: pd.Series
    eligible: pd.DataFrame
    extras: dict = field(default_factory=dict)

    @property
    def dates(self) -> pd.DatetimeIndex:
        return self.panel["close"].index


class Pipeline:
    def __init__(self, cfg: Config, store: Store | None = None, provider: PriceProvider | None = None,
                 news_override: dict[str, pd.DataFrame] | None = None):
        self.cfg = cfg
        self.store = store
        self.provider = provider or make_provider(cfg)
        self.news_override = news_override or {}
        self.drop_partial_bar = True   # live use: ignore today's still-forming daily bar

    # ------------------------------------------------------------------ data
    def load_prices(self, market: str, end: date | None = None) -> tuple[dict, pd.DataFrame, pd.Series, dict]:
        mc = self.cfg.market(market)
        names = get_universe(mc["universe"])
        funds = funds_of(self.cfg, market)
        names = {**names, **{t: names.get(t, FUND_NAMES.get(t, "index fund")) for t in funds}}
        years = int(self.cfg.get("data.history_years", 6))
        end = end or date.today()
        start = end - timedelta(days=int(365.25 * years))
        tickers = list(names)
        bench_t = mc.get("benchmark")
        hist = self.provider.history(tickers + ([bench_t] if bench_t and bench_t not in tickers else []), start, end)
        bench_df = (hist.get(bench_t) if bench_t in funds else hist.pop(bench_t, None)) if bench_t else None
        hist = {t: df for t, df in hist.items() if t in names and len(df) > 260}
        panel = to_panel(hist)
        idx = panel["close"].index
        if bench_df is not None and len(bench_df):
            bench = bench_df["close"].reindex(idx).ffill()
        else:  # equal-weight universe as a stand-in benchmark
            bench = (1 + panel["close"].pct_change(fill_method=None).mean(axis=1).fillna(0)).cumprod()
        return {t: names[t] for t in hist}, panel, bench, hist

    def news_frame(self, market: str, since: pd.Timestamp) -> pd.DataFrame:
        if market in self.news_override:
            return self.news_override[market]
        if self.store is None:
            return pd.DataFrame()
        return self.store.news_df(market, since.tz_localize("UTC").isoformat() if since.tzinfo is None else since.isoformat())

    def build(self, market: str, end: date | None = None) -> MarketState:
        mc = self.cfg.market(market)
        names, panel, bench, _ = self.load_prices(market, end)
        if panel["close"].empty:
            raise RuntimeError(f"No price data for {market}")
        if end is None and self.drop_partial_bar:
            panel, bench = _drop_unfinished_bar(panel, bench, mc)
        # forward-fill short gaps (holidays/missing prints), never across >3 days
        for k in ("open", "high", "low", "close"):
            panel[k] = panel[k].ffill(limit=3)
        panel["volume"] = panel["volume"].fillna(0)
        dates, tickers = panel["close"].index, list(panel["close"].columns)
        feats = compute_features(panel)
        news = daily_news_features(self.news_frame(market, dates[0]), dates, tickers,
                                   half_life_days=float(self.cfg.get("news.half_life_days", 2.0)))
        feats["news_sentiment"] = news["sentiment"]
        feats["news_count"] = np.log1p(news["news_count"])
        X = stack_features(feats, rank=True)
        horizon = int(strategy_cfg(self.cfg, market).get("horizon_days", 5))
        y_rank, y_ex = make_labels(panel["close"], horizon)
        manip, comps = manipulation_scores(panel, news, market)
        expo, label = regime_exposure(bench, self.cfg.get("strategy.regime", {}) or {})
        turnover = (panel["close"] * panel["volume"]).rolling(20, min_periods=15).mean()
        eligible = (turnover >= float(mc.get("min_avg_turnover", 0))) & \
                   (panel["close"] >= float(mc.get("min_price", 0)))
        return MarketState(market, names, panel, bench, feats, X, y_rank, y_ex, news, manip, comps,
                           expo.reindex(dates).fillna(1.0), label.reindex(dates).fillna("n/a"), eligible)


def _drop_unfinished_bar(panel: dict, bench: pd.Series, mc: dict) -> tuple[dict, pd.Series]:
    """During market hours data vendors include today's half-formed daily bar. The
    model was trained on completed days, so drop it until the session has closed."""
    from datetime import datetime
    from zoneinfo import ZoneInfo

    tz = ZoneInfo(mc.get("timezone", "UTC"))
    now = datetime.now(tz)
    hh, mm = (int(x) for x in mc.get("close", "16:00").split(":"))
    last = panel["close"].index[-1]
    if last.date() == now.date() and (now.hour, now.minute) < (hh, mm):
        panel = {k: v.iloc[:-1] for k, v in panel.items()}
        bench = bench.iloc[:-1]
    return panel, bench


def strategy_cfg(cfg: Config, market: str) -> dict:
    """Strategy settings for one market: `strategy` with `markets.<M>.strategy` laid over it
    (model settings are merged key by key), so each market can use the model that tested best."""
    import copy
    s = copy.deepcopy(cfg.get("strategy", {}) or {})
    ov = (cfg.get(f"markets.{market}", {}) or {}).get("strategy") or {}
    for k, v in ov.items():
        s[k] = {**s[k], **v} if isinstance(v, dict) and isinstance(s.get(k), dict) else v
    return s


def market_param(cfg: Config, market: str, key: str, section: str, default):
    """Per-market override (markets.<M>.<key>) falling back to <section>.<key>."""
    mc = cfg.get(f"markets.{market}", {}) or {}
    if key in mc:
        return mc[key]
    return cfg.get(f"{section}.{key}", default)


def effective_top_k(cfg: Config, market: str, equity: float | None, gross: float) -> int:
    """Small accounts hold fewer, larger positions so each one is worth buying
    (flat per-trade fees eat tiny positions)."""
    k = int(market_param(cfg, market, "top_k", "strategy", 8))
    min_val = float(market_param(cfg, market, "min_position_value", "strategy", 0) or 0)
    if equity and min_val > 0:
        k = max(1, min(k, int(equity * gross // min_val)))
    return k


def spike_flags(state: MarketState, d: pd.Timestamp, universe: list[str]) -> set[str]:
    """Stocks that just spiked: do not chase them with a NEW buy (held ones are untouched).
    Over the last two sessions: a 10%+ day, 3x volume with a 4%+ move, an 8%+ opening gap,
    a high-low range above 13% of the close, or volume above 5x its 20-day average."""
    P = state.panel
    if d not in P["close"].index:
        return set()
    i = P["close"].index.get_loc(d)
    if i < 22:
        return set()
    out = set()
    c, o, h, lo, v = (P[k][universe] for k in ("close", "open", "high", "low", "volume"))
    for j in (i - 1, i):
        ret = c.iloc[j] / c.iloc[j - 1] - 1
        gap = o.iloc[j] / c.iloc[j - 1] - 1
        rng = (h.iloc[j] - lo.iloc[j]) / c.iloc[j]
        vr = v.iloc[j] / v.iloc[j - 20:j].mean()
        bad = (ret.abs() >= 0.10) | ((vr >= 3) & (ret.abs() >= 0.04)) | (gap.abs() >= 0.08) | (rng > 0.13) | (vr > 5)
        out |= set(bad[bad.fillna(False)].index)
    return out


def funds_of(cfg: Config, market: str) -> dict[str, float]:
    """{fund: share of the money} when this market simply holds funds, else {}.
    strategy.pattern: "fund:SPY" (one fund) or "funds" with strategy.funds: {A: 1, B: 1, C: 1}."""
    sm = strategy_cfg(cfg, market)
    pat = str(sm.get("pattern") or "")
    if pat.startswith("fund:"):
        return {pat[5:]: 1.0}
    if pat == "funds":
        f = {str(t): float(w) for t, w in (sm.get("funds") or {}).items() if float(w) > 0}
        return {t: w / sum(f.values()) for t, w in f.items()}
    return {}


def risk_exposure(state: MarketState, d: pd.Timestamp, control: str) -> float:
    """How much of the money may be invested: 'brake' (market trend and calm), 'trend' (all in only
    above the 200-day average), 'plain'/'vol' (all in; 'vol' scales afterwards by the picks' risk)."""
    if control == "brake":
        return float(state.exposure.get(d, 1.0))
    if control == "trend":
        b = state.bench.loc[:d].dropna()
        if len(b) < 150:
            return 1.0
        return 1.0 if b.iloc[-1] >= b.iloc[-200:].mean() else 0.0
    return 1.0


def vol_scale(state: MarketState, d: pd.Timestamp, picks: list[str], days: int = 63) -> float:
    """Index's 1-year jumpiness / the picks' recent jumpiness, at most 1 (the rest stays in cash)."""
    c = state.panel["close"].loc[:d]
    r = c[picks].pct_change(fill_method=None).iloc[-days:]
    pv = r.mean(axis=1).std(ddof=1) * math.sqrt(252)
    br = state.bench.loc[:d].pct_change(fill_method=None).iloc[-252:]
    iv = br.std(ddof=1) * math.sqrt(252)
    if not (pv > 0) or not (iv > 0):
        return 1.0
    return float(min(1.0, iv / pv))


def compute_targets(state: MarketState, d: pd.Timestamp, ml_scores: pd.Series, held: set[str],
                    cfg: Config, exclusions: set[str] | None = None,
                    equity: float | None = None) -> tuple[dict[str, float], pd.DataFrame, dict]:
    """Same function for backtest and live. Returns (targets, signal table, banned)."""
    s = cfg.get("strategy", {})
    r = cfg.get("risk", {})
    sv = cfg.get("surveillance", {})
    m = state.market
    funds = funds_of(cfg, m)
    if funds:                                   # hold funds; the risk rule decides how much
        gross = float(r.get("max_gross_exposure", 0.95)) * risk_exposure(
            state, d, strategy_cfg(cfg, m).get("risk_control", "plain"))
        t = {f: w * gross for f, w in funds.items()} if gross > 0 else {}
        n = len(funds)
        return t, pd.DataFrame({"ml": [1.0] * n, "sentiment": [np.nan] * n, "manipulation": [np.nan] * n,
                                "combined": [1.0] * n, "target_weight": [t.get(f, 0.0) for f in funds],
                                "flags": [""] * n}, index=list(funds)), {}
    exclusions = {x.upper() for x in (exclusions if exclusions is not None else r.get("exclusions", []))}

    elig_row = state.eligible.loc[d] if d in state.eligible.index else pd.Series(False, index=ml_scores.index)
    sm = strategy_cfg(cfg, m)
    top_tov = int(sm.get("top_by_turnover", 0) or 0)
    if top_tov and d in state.panel["close"].index:      # pick only among the most-traded, exactly as tested
        i = state.panel["close"].index.get_loc(d)
        tov = (state.panel["close"].iloc[max(0, i - 19):i + 1] * state.panel["volume"].iloc[max(0, i - 19):i + 1]).mean()
        elig_row = elig_row & (tov.rank(ascending=False).reindex(elig_row.index) <= top_tov)
    universe = [t for t in ml_scores.index if bool(elig_row.get(t, False)) or t in held]
    ml = ml_scores.reindex(universe)
    sent = state.news["sentiment"].loc[d].reindex(universe) if d in state.news["sentiment"].index else None
    manip_now = state.manip.loc[d].reindex(universe) if d in state.manip.index else None

    banned: dict[str, float] = {}
    if sv.get("enabled", True):
        banned = banned_set(state.manip[universe] if universe else state.manip, d,
                            float(sv.get("exclude_threshold", 0.55)), int(sv.get("cooloff_days", 30)))
    banned_all = set(banned) | {t for t in universe if t.upper() in exclusions}
    spikes = spike_flags(state, d, universe) if s.get("spike_block", False) else set()
    # not eligible anymore (illiquid/cheap) -> no new buys, but keep scoring held names
    not_elig = {t for t in universe if not bool(elig_row.get(t, False))}

    control = sm.get("risk_control", "brake")
    expo = risk_exposure(state, d, control)
    gross = float(r.get("max_gross_exposure", 0.95)) * expo
    k = effective_top_k(cfg, m, equity, gross)
    max_pos = float(market_param(cfg, m, "max_position_pct", "risk", 0.15))
    # small accounts: a stock whose single share (or HK lot) costs more than its slot can't be
    # bought - skip it so the next-best affordable stock gets the slot
    too_dear: set[str] = set()
    mc = cfg.market(m)
    if equity and not mc.get("allow_fractional", False) and d in state.panel["close"].index:
        from .data.lots import lots_for
        lots = lots_for(cfg, m)
        share = min(max_pos, gross / k) if sm.get("weighting") == "equal" and gross > 0 else max_pos
        slot = float(equity) * share * 0.98                 # a little room: the price moves before we buy
        px = state.panel["close"].loc[d]
        too_dear = {t for t in universe if t not in held and float(px.get(t, np.nan)) * lots[t] > slot}

    combined = combine_signals(ml, sent, manip_now, sm.get("signal_weights", {}))
    vol = state.feats["vol_60"].loc[d].reindex(universe) if d in state.feats["vol_60"].index else pd.Series(dtype=float)
    from .data.universe import SECTORS
    targets = select_and_weight(
        combined, vol, held=held - banned_all,
        banned=banned_all | (not_elig - held) | (spikes - held) | too_dear,
        sectors=SECTORS, max_per_sector=int(s.get("max_per_sector", 0) or 0),
        top_k=k, hold_buffer=float(sm.get("hold_buffer", 2.0)),
        weighting=sm.get("weighting", "inverse_vol"),
        max_pos=max_pos,
        gross=gross,
    )
    if control == "vol" and targets:   # never take more risk than the index (strategy-lab 'vol')
        scale = vol_scale(state, d, list(targets))
        targets = {t: w * scale for t, w in targets.items()}
    table = pd.DataFrame({"ml": ml, "sentiment": sent if sent is not None else np.nan,
                          "manipulation": manip_now if manip_now is not None else np.nan,
                          "combined": combined})
    table["target_weight"] = pd.Series(targets).reindex(table.index).fillna(0.0)
    flags = {}
    for t in table.index:
        f = []
        if t in banned:
            f.append(f"BANNED manip={banned[t]:.2f} [{explain(state.manip_comps, d, t)}]")
        if t.upper() in exclusions:
            f.append("EXCLUDED (insider rules)")
        if t in not_elig:
            f.append("illiquid/low price")
        if t in too_dear:
            f.append("one share/lot costs more than a position slot")
        flags[t] = "; ".join(f)
    table["flags"] = pd.Series(flags)
    return targets, table.sort_values("combined", ascending=False), banned
