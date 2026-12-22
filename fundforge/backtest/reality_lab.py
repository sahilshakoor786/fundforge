"""`reality-lab`: what would YOUR small account really have earned?

Earlier labs asked "does the idea work?" with a big frictionless portfolio. This one runs the bot's own
trading code day by day on the real account size: whole shares, real Hong Kong lots, the flat fee on
every sale, slippage, the 15% stop-everything rule, and picks limited to what the account can afford.
It is compared with simply holding an index FUND, dividends included (the plain index leaves them out).

List bias: for India and Hong Kong only today's company lists exist, which flatters old results. The US
has the real past lists, so the same test is run there both ways; the gap is subtracted from India/HK.

Rule fixed BEFORE the results, per market:
  1. Stocks are used only if, after subtracting the list bias, they beat the index fund in BOTH halves
     and even the unluckiest starting day beats the fund over the whole period.
  2. Otherwise hold a fund. India: the momentum fund if it beat the index fund over its own life
     (its long official record since 2005 also did), else the index fund. US and HK: the index fund.
  3. The trend filter goes on a fund only if it gave a better return per unit of risk in both halves.
"""
from __future__ import annotations

import copy
import math
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import Config
from ..models.regime import regime_exposure
from ..pipeline import MarketState, make_provider
from .engine import run_backtest
from . import pattern_lab as pl

VERSION = "reality-lab v2"
INDEX_FUND = {"NSE": "NIFTYBEES.NS", "US": "SPY", "HK": "2800.HK"}
MOMENTUM_FUNDS = ["MOMOMENTUM.NS", "MOM30IETF.NS", "HDFCMOMENT.NS", "MOMENTUM30.NS"]
SLIP_BPS = 5
# smallest real broker fee per sale (India: depository charge; HK: minimum commission, both ways)
FLAT = {"NSE": 16.0, "US": 0.0, "HK": 36.0}
OFFSETS = (0, 5, 10, 15)


def light_state(cfg: Config, m: str, panel: dict, bench: pd.Series, elig: pd.DataFrame) -> MarketState:
    c = panel["close"]
    zeros = pd.DataFrame(0.0, index=c.index, columns=c.columns)
    expo, label = regime_exposure(bench, cfg.get("strategy.regime", {}) or {})
    fwd = c.shift(-21) / c - 1
    yx = fwd.sub(fwd.mean(axis=1), axis=0).stack()
    return MarketState(m, {t: t for t in c.columns}, panel, bench,
                       {"vol_60": c.pct_change(fill_method=None).rolling(60, min_periods=40).std()},
                       pd.DataFrame(), pd.Series(dtype=float), yx, {"sentiment": zeros, "news_count": zeros},
                       zeros, {}, expo.reindex(c.index).fillna(1.0), label.reindex(c.index).fillna("n/a"), elig)


def cfg_with(cfg: Config, m: str, market: dict, strategy: dict, kill: float = 0.15) -> Config:
    c = Config(copy.deepcopy(cfg.data), cfg.path)
    mc = c.data["markets"][m]
    mc["cost_bps_per_side"] = float(mc.get("cost_bps_per_side", 10)) + SLIP_BPS
    mc["flat_fee_per_sell"] = FLAT[m]
    mc.update(market)
    mc["strategy"] = {**strategy, "score_smoothing_days": 1,
                      "signal_weights": {"ml": 1.0, "sentiment": 0.0, "manipulation_penalty": 0.0}}
    c.data.setdefault("risk", {})["max_drawdown_kill_pct"] = kill
    return c


def measure(eq: pd.Series, fund: pd.Series) -> dict:
    f = fund.reindex(eq.index).ffill()
    r, h = eq.pct_change().dropna(), len(eq) // 2

    def yearly(x):
        return (x.iloc[-1] / x.iloc[0]) ** (252 / max(len(x) - 1, 1)) - 1

    def sharpe(x):
        q = x.pct_change().dropna()
        return q.mean() / q.std() * math.sqrt(252) if q.std() > 0 else 0.0
    return {"yearly": yearly(eq), "h1": yearly(eq.iloc[:h]) - yearly(f.iloc[:h]),
            "h2": yearly(eq.iloc[h:]) - yearly(f.iloc[h:]), "vs_fund": yearly(eq) - yearly(f),
            "sharpe": sharpe(eq), "s1": sharpe(eq.iloc[:h]), "s2": sharpe(eq.iloc[h:]),
            "worst": float((eq / eq.cummax() - 1).min()), "n": len(r)}


def simulate(state: MarketState, cfg: Config, scores: pd.DataFrame, fund: pd.Series, start: pd.Timestamp,
             offsets=OFFSETS) -> dict:
    """The live trading code, day by day, from several starting days (one start can be lucky)."""
    runs = []
    for k in offsets:
        sc = scores[scores.index >= start].iloc[k:]
        res = run_backtest(state, cfg, preds=sc.stack())
        x = measure(res.equity, fund)
        x.update({"fees": res.stats.get("flat_fees_per_year_pct", 0.0), "trades": len(res.trades) / (x["n"] / 252)})
        runs.append(x)
    out = {k: float(np.mean([r[k] for r in runs])) for k in runs[0]}
    out["low"], out["high"] = min(r["yearly"] for r in runs), max(r["yearly"] for r in runs)
    out["low_vs_fund"] = min(r["vs_fund"] for r in runs)
    return out


def fund_state(cfg, m, df: pd.DataFrame, bench: pd.Series) -> MarketState:
    t = df.attrs["ticker"]
    panel = {k: df[[k]].rename(columns={k: t}) for k in ("open", "high", "low", "close", "volume")}
    b = bench.reindex(df.index).ffill()
    return light_state(cfg, m, panel, b, pd.DataFrame(True, index=df.index, columns=[t]))


def line(name: str, r: dict) -> str:
    return (f"  {name:<44} {r['yearly'] * 100:>6.1f}% {r['vs_fund'] * 100:>+7.1f}% {r['h1'] * 100:>+7.1f}% "
            f"{r['h2'] * 100:>+7.1f}% {r['low'] * 100:>6.1f}..{r['high'] * 100:<5.1f} {r['sharpe']:>5.2f} "
            f"{r['worst'] * 100:>7.1f}% {r['fees'] * 100:>5.1f}% {r['trades']:>6.0f}")


HEAD = (f"  {'method':<44} {'yearly':>7} {'vs fund':>8} {'half 1':>8} {'half 2':>8} {'range by start':>14} "
        f"{'risk':>4} {'worst':>8} {'fees':>6} {'trades/yr':>9}")


def cmd_reality_lab(cfg: Config, args) -> None:
    markets = [m for m in ("US", "NSE", "HK") if cfg.get(f"markets.{m}.enabled")]
    prov = make_provider(cfg)
    L = [f"=== {VERSION} ===", __doc__.split("Rule fixed")[0].strip(), "",
         "Rule fixed before the results:" + __doc__.split("Rule fixed BEFORE the results, per market:")[1].rstrip(), ""]
    bias, rows, decisions = 0.0, [], {}

    def say(*x):
        for i in x:
            L.append(i)
            print(i, flush=True)
    for m in markets:
        panel, bench, elig = pl.market_data(cfg, m, 11)
        start = panel["close"].index[260]
        scores = pl.scores(panel, bench, only={"momentum_nse"})["momentum_nse"].where(elig).rank(axis=1, pct=True)
        end = date.today()
        funds = prov.history([INDEX_FUND[m]] + (MOMENTUM_FUNDS if m == "NSE" else []), end - timedelta(days=4015), end)
        ix = funds.get(INDEX_FUND[m])
        if ix is None or len(ix) < 500:
            say(f"{m}: no index fund history, skipped", "")
            continue
        ix = ix[(ix["close"] > 0) & (ix.index <= panel["close"].index[-1])]
        fund_close = ix["close"].reindex(panel["close"].index).ffill()
        st = light_state(cfg, m, panel, bench, elig)
        base = {"pattern": "momentum_nse", "weighting": "equal", "hold_buffer": 2.5}
        control = "trend" if m == "NSE" else "plain"
        cap = float(cfg.get(f"markets.{m}.starting_capital"))
        say(f"{m}: {panel['close'].shape[1]} stocks, {start.date()} to {panel['close'].index[-1].date()}, "
            f"account {cap:,.0f}, fund {INDEX_FUND[m]}", HEAD)
        res = {}
        tests = [("momentum stocks, every 10 days (as live now)", 10, 0.15, cap),
                 ("momentum stocks, monthly", 21, 0.15, cap), ("momentum stocks, every 3 months", 63, 0.15, cap),
                 ("momentum stocks, monthly, stop at -30%", 21, 0.30, cap),
                 ("momentum stocks, monthly, 20x bigger account", 21, 0.30, cap * 20)]
        for name, every, kill, money in tests:
            c = cfg_with(cfg, m, {"rebalance_every_days": every, "starting_capital": money},
                         {**base, "risk_control": control}, kill)
            res[name] = simulate(st, c, scores, fund_close, start)
            say(line(name, res[name]))
        # funds, held through the same code
        def hold(df, t, control, since, reference):
            df = df.copy()
            df.attrs["ticker"] = t
            fs = fund_state(cfg, m, df, bench)
            c = cfg_with(cfg, m, {"rebalance_every_days": 21, "max_position_pct": 0.97, "starting_capital": cap},
                         {"pattern": f"fund:{t}", "risk_control": control, "weighting": "equal"}, 0.99)
            one = pd.DataFrame(1.0, index=df.index, columns=[t])
            return simulate(fs, c, one, reference, since)
        idx_runs = {}
        for control_f in ("plain", "trend"):
            name = f"index fund {INDEX_FUND[m]}" + (" + trend filter" if control_f == "trend" else "")
            idx_runs[control_f] = res[name] = hold(ix, INDEX_FUND[m], control_f, start, fund_close)
            say(line(name, res[name]))
        if m == "US":            # how much does using TODAY's list flatter the result?
            from ..data.universe import dynamic_universe
            now = [t for t in dynamic_universe("us_500") if t in panel["close"].columns]
            tov = (panel["close"] * panel["volume"]).rolling(20, min_periods=15).mean()
            e2 = pd.DataFrame(False, index=elig.index, columns=elig.columns)
            e2[now] = tov[now].rank(axis=1, ascending=False) <= 300
            c = cfg_with(cfg, m, {"rebalance_every_days": 21}, {**base, "risk_control": "plain"}, 0.30)
            fake = simulate(light_state(cfg, m, panel, bench, e2), c,
                            pl.scores(panel, bench, only={"momentum_nse"})["momentum_nse"].where(e2).rank(axis=1, pct=True),
                            fund_close, start)
            say(line("(check) monthly, but on TODAY's list", fake))
            real = res["momentum stocks, monthly, stop at -30%"]
            bias = max(0.0, fake["yearly"] - real["yearly"])
            say(f"  -> using today's list adds {bias * 100:.1f} points a year of fake profit; subtracted from India and HK")
        cut = 0.0 if m == "US" else bias
        ok = {n: r for n, r in res.items() if n.startswith("momentum stocks") and "bigger" not in n
              and r["trades"] > 0.5 and r["h1"] - cut > 0 and r["h2"] - cut > 0 and r["low_vs_fund"] - cut > 0}
        pick = max(ok, key=lambda n: ok[n]["sharpe"]) if ok else None
        fund, fr = INDEX_FUND[m], idx_runs
        if m == "NSE":
            for t in MOMENTUM_FUNDS:
                df = funds.get(t)
                if df is None or len(df) < 400:
                    say(f"  (no usable history for {t})")
                    continue
                df = df[df["close"] > 0]
                since = df.index[0]
                r = {k: hold(df, t, k, since, fund_close) for k in ("plain", "trend")}
                own = simulate(st, cfg_with(cfg, m, {"rebalance_every_days": 21}, {**base, "risk_control": "plain"}, 0.30),
                               scores, fund_close, max(since, start))
                say(f"  since {since.date()}:", line(f"  momentum fund {t}", r["plain"]),
                    line(f"  momentum fund {t} + trend filter", r["trend"]),
                    line("  momentum stocks, monthly (same dates)", own))
                rows += [{"market": m, "method": f"{t} {k}", **v} for k, v in r.items()]
                if fund == INDEX_FUND[m] and r["plain"]["vs_fund"] > 0:
                    fund, fr = t, r
        if pick:
            decisions[m] = pick
        else:
            t_on = fr["trend"]["s1"] > fr["plain"]["s1"] and fr["trend"]["s2"] > fr["plain"]["s2"]
            decisions[m] = (f"fund:{fund} {'trend' if t_on else 'plain'}" if fr["plain"]["trades"] > 0
                            else "nothing buyable: the account is smaller than one lot of the fund")
        rows += [{"market": m, "method": n, **r} for n, r in res.items()]
        say(f"  => {m}: {decisions[m]}", "")
    L.append("DECISIONS: " + "; ".join(f"{m} = {d}" for m, d in decisions.items()))
    txt = "\n".join(L) + "\n"
    Path(args.out).write_text(txt)
    pd.DataFrame(rows).to_csv(Path(args.out).with_suffix(".csv"), index=False)
    print(L[-1])
