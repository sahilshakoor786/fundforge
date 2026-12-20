"""`model-lab`: try different versions of the stock-ranking model on ~5 years of real prices.

Every version is trained walk-forward (only on the past, re-trained every few weeks) and
traded through the same backtest with the same costs. The Deflated Sharpe counts every
version tried, so a version that only looks good by luck is marked down.

Rule decided BEFORE the results (written into the report): in each market a version
replaces the current model only if
  * its deflated Sharpe is at least 0.10 higher than the current model's,
  * its daily IC (how well it ranks stocks) is higher, and
  * its worst fall is not more than 5 points deeper.
"""
from __future__ import annotations

import copy
import dataclasses
import time
from pathlib import Path

from ..config import Config
from ..models.ranker import CrossSectionalRanker, information_coefficient, make_labels
from ..pipeline import Pipeline, strategy_cfg
from .engine import run_backtest

VERSION = "model-lab v1"
# name -> (strategy overrides for the model, rule overrides). horizon = how many days ahead it ranks.
VARIANTS = {
    "current":       ({}, {}),
    "horizon_5d":    ({"horizon_days": 5}, {}),
    "horizon_10d":   ({"horizon_days": 10}, {}),
    "deeper_trees":  ({"model": {"num_leaves": 31, "n_estimators": 500, "learning_rate": 0.02}}, {}),
    "simpler_trees": ({"model": {"num_leaves": 7, "min_child_samples": 200}}, {}),
    "recent_2y":     ({"model": {"train_window_days": 500}}, {}),
    "retrain_2wk":   ({"model": {"retrain_every_days": 10}}, {}),
    # risk-taking versions (pretend money only): fewer, bigger positions with the current model
    "concentrated":  ({}, {"top_k": 3, "max_position_pct": 0.40}),
}


def _apply(cfg: Config, market: str, strat_ov: dict, rule_ov: dict) -> Config:
    c2 = Config(copy.deepcopy(cfg.data), cfg.path)
    if strat_ov:
        cur = copy.deepcopy(c2.get(f"markets.{market}.strategy", {}) or {})
        for k, v in strat_ov.items():
            cur[k] = {**cur.get(k, {}), **v} if isinstance(v, dict) else v
        c2.set(f"markets.{market}.strategy", cur)
    for k, v in rule_ov.items():
        c2.set(f"markets.{market}.{k}", v)
        if k == "max_position_pct":
            c2.set("risk.max_position_pct", max(float(c2.get("risk.max_position_pct", 0.15)), v))
            c2.set("risk.max_order_value_pct", max(float(c2.get("risk.max_order_value_pct", 0.2)), v))
    return c2


def winners(rows: list[dict]) -> dict[str, str]:
    """Apply the pre-set rule: market -> winning version (only if it clearly beats 'current')."""
    out = {}
    for m in {r["market"] for r in rows}:
        cur = next((r for r in rows if r["market"] == m and r["variant"] == "current"), None)
        if cur is None:
            continue
        best = None
        for r in rows:
            if r["market"] != m or r["variant"] == "current":
                continue
            if r["dsr"] >= cur["dsr"] + 0.10 and r["ic"] > cur["ic"] and r["maxdd"] >= cur["maxdd"] - 0.05:
                if best is None or r["dsr"] > best["dsr"]:
                    best = r
        out[m] = best["variant"] if best else "current"
    return out


def cmd_model_lab(cfg: Config, args) -> None:
    pipe = Pipeline(cfg)
    rows: list[dict] = []
    L = [f"=== {VERSION} ===",
         "Each version trained only on the past and traded with the same costs. ~5 years of real prices.",
         "Rule set before the results: a version replaces the current model in a market only if deflated",
         "Sharpe is 0.10+ higher, daily IC is higher, and the worst fall is at most 5 points deeper.",
         "Daily IC is measured the same way for every version: ranking of the next 10 days' return vs the market.",
         f"{'market':<5} {'version':<14} {'yearly':>8} {'vs index':>9} {'worst fall':>10} {'sharpe':>7} "
         f"{'deflated':>9} {'daily IC':>9} {'trades':>7} {'minutes':>8}"]
    for m in cfg.enabled_markets():
        st = pipe.build(m)
        y10 = make_labels(st.panel["close"], 10)[1]      # common yardstick for every version
        base_preds = None
        for name, (sov, rov) in VARIANTS.items():
            t0 = time.time()
            c2 = _apply(cfg, m, sov, rov)
            s = strategy_cfg(c2, m)
            h = int(s.get("horizon_days", 20))
            st2 = st
            if h != int(strategy_cfg(cfg, m).get("horizon_days", 20)):
                yr, ye = make_labels(st.panel["close"], h)
                st2 = dataclasses.replace(st, y_rank=yr, y_excess=ye)
            if not sov and base_preds is not None:
                preds = base_preds                         # rule-only version: same model predictions
            else:
                preds = CrossSectionalRanker(s.get("model", {}), h).walk_forward(st2.X, st2.y_rank)
                if not sov:
                    base_preds = preds
            # judge every version on the same yardstick: ranking of the current horizon's returns
            r = run_backtest(st2, c2, preds=preds, n_trials=len(VARIANTS))
            x = r.stats
            ic = information_coefficient(preds, y10)
            row = {"market": m, "variant": name, "cagr": x.get("cagr", 0), "excess": x.get("excess_cagr", 0),
                   "maxdd": x.get("max_drawdown", 0), "sharpe": x.get("sharpe", 0), "dsr": x.get("dsr", 0),
                   "ic": float(ic.mean()) if len(ic) else 0.0, "trades": len(r.trades)}
            rows.append(row)
            L.append(f"{m:<5} {name:<14} {row['cagr'] * 100:>7.2f}% {row['excess'] * 100:>8.2f}% "
                     f"{row['maxdd'] * 100:>9.2f}% {row['sharpe']:>7.2f} {row['dsr']:>9.2f} {row['ic']:>9.4f} "
                     f"{row['trades']:>7} {(time.time() - t0) / 60:>8.1f}")
            print(L[-1], flush=True)
        L.append("")
    w = winners(rows)
    L.append("WINNERS (by the rule above):")
    for m, v in sorted(w.items()):
        L.append(f"  {m}: {v}" + ("  (keep the current model)" if v == "current" else ""))
    L.append("Settings: " + "; ".join(f"{k} = {VARIANTS[k][0] or VARIANTS[k][1]}" for k in VARIANTS if k != "current"))
    txt = "\n".join(L) + "\n"
    Path(args.out).write_text(txt)
    print(txt)


# ------------------------------------------------------------------ bigger stock lists
UNIVERSE_VERSION = "universe-lab v1"
UNIVERSE_SUITE = {   # market -> version -> (stock list or None for the current one, model overrides)
    "NSE": {
        "current":          (None, {}),
        "nifty200":         ("nse_200", {}),
        "nifty200_simpler": ("nse_200", {"model": {"num_leaves": 7, "min_child_samples": 200}}),
        "nifty200_h5d":     ("nse_200", {"horizon_days": 5}),
        "nifty200_h10d":    ("nse_200", {"horizon_days": 10}),
    },
}


def cmd_universe_lab(cfg: Config, args) -> None:
    """Does the model rank better with more stocks to choose from (NIFTY 200 instead of 60 big names)?"""
    n_trials = len(VARIANTS) + sum(len(v) for v in UNIVERSE_SUITE.values())   # count every version ever tried
    rows: list[dict] = []
    L = [f"=== {UNIVERSE_VERSION} ===",
         "Same test as model-lab, but choosing from more stocks (NIFTY 200 incl. mid caps) instead of the 60 big ones.",
         "Same rule: switch only if deflated Sharpe is 0.10+ higher, daily IC (10-day ranking) is higher, and the",
         "worst fall is at most 5 points deeper. Note: both lists are TODAY's members, which flatters old results.",
         f"{'market':<5} {'version':<17} {'stocks':>6} {'yearly':>8} {'vs index':>9} {'worst fall':>10} {'sharpe':>7} "
         f"{'deflated':>9} {'daily IC':>9} {'trades':>7}"]
    for m, vs in UNIVERSE_SUITE.items():
        if not cfg.get(f"markets.{m}.enabled"):
            continue
        st_key, st = None, None
        for name, (uni, sov) in vs.items():
            c2 = _apply(cfg, m, sov, {"universe": uni} if uni else {})
            key = uni or "base"
            if key != st_key:
                st = None                                   # free the old list's data first (1 GB server)
                st = Pipeline(c2).build(m)
                st_key = key
            s = strategy_cfg(c2, m)
            h = int(s.get("horizon_days", 20))
            st2 = st
            if h != int(strategy_cfg(cfg, m).get("horizon_days", 20)):
                yr, ye = make_labels(st.panel["close"], h)
                st2 = dataclasses.replace(st, y_rank=yr, y_excess=ye)
            preds = CrossSectionalRanker(s.get("model", {}), h).walk_forward(st2.X, st2.y_rank)
            r = run_backtest(st2, c2, preds=preds, n_trials=n_trials)
            x = r.stats
            ic = information_coefficient(preds, make_labels(st.panel["close"], 10)[1])
            row = {"market": m, "variant": name, "cagr": x.get("cagr", 0), "excess": x.get("excess_cagr", 0),
                   "maxdd": x.get("max_drawdown", 0), "sharpe": x.get("sharpe", 0), "dsr": x.get("dsr", 0),
                   "ic": float(ic.mean()) if len(ic) else 0.0, "trades": len(r.trades)}
            rows.append(row)
            L.append(f"{m:<5} {name:<17} {st.panel['close'].shape[1]:>6} {row['cagr'] * 100:>7.2f}% "
                     f"{row['excess'] * 100:>8.2f}% {row['maxdd'] * 100:>9.2f}% {row['sharpe']:>7.2f} "
                     f"{row['dsr']:>9.2f} {row['ic']:>9.4f} {row['trades']:>7}")
            print(L[-1], flush=True)
        L.append("")
    w = winners(rows)
    L.append("WINNERS (by the rule above):")
    for m, v in sorted(w.items()):
        L.append(f"  {m}: {v}" + ("  (keep the current list and model)" if v == "current" else ""))
    txt = "\n".join(L) + "\n"
    Path(args.out).write_text(txt)
    print(txt)
