"""`ab-test`: does a rule help? Same predictions, same prices, same costs - only the rule changes.

Variants (each compared with the current bot):
  spike_block   no NEW buys right after a price/volume spike
  sector_cap    at most 2 stocks per industry
  stops         sell a stock 7% below its cost or 9% below its high since bought
  all_three     all of the above together
  cash_20pct    always keep 20% in cash (now 5%)
  brake_10pct   go to cash after a 10% fall from the peak (now 15%)
The Deflated Sharpe counts every variant as a trial, so a lucky variant is marked down.
"""
from __future__ import annotations

import copy
from pathlib import Path

from ..config import Config
from ..models.ranker import CrossSectionalRanker
from ..pipeline import Pipeline
from .engine import run_backtest

VARIANTS = {
    "current_bot": {},
    "spike_block": {"strategy.spike_block": True},
    "sector_cap": {"strategy.max_per_sector": 2},
    "stops": {"risk.stop_loss_pct": 0.07, "risk.trailing_stop_pct": 0.09},
    "all_three": {"strategy.spike_block": True, "strategy.max_per_sector": 2,
                  "risk.stop_loss_pct": 0.07, "risk.trailing_stop_pct": 0.09},
    "cash_20pct": {"risk.max_gross_exposure": 0.80},
    "brake_10pct": {"risk.max_drawdown_kill_pct": 0.10},
}


def cmd_ab_test(cfg: Config, args) -> None:
    pipe = Pipeline(cfg)
    lines = ["=== ab-test v1 ===", "Same predictions, prices and costs; only the rule changes. Real prices, ~4.7 years.",
             f"{'market':<5} {'variant':<12} {'yearly':>8} {'vs index':>9} {'worst fall':>10} {'sharpe':>7} "
             f"{'deflated':>9} {'turnover':>9} {'trades':>7}"]
    for m in cfg.enabled_markets():
        st = pipe.build(m)
        s = cfg.get("strategy", {})
        preds = CrossSectionalRanker(s.get("model", {}), int(s.get("horizon_days", 5))).walk_forward(st.X, st.y_rank)
        for name, ov in VARIANTS.items():
            c2 = Config(copy.deepcopy(cfg.data), cfg.path)
            for k, v in ov.items():
                c2.set(k, v)
            r = run_backtest(st, c2, preds=preds, n_trials=len(VARIANTS))
            x = r.stats
            lines.append(f"{m:<5} {name:<12} {x.get('cagr', 0) * 100:>7.2f}% {x.get('excess_cagr', 0) * 100:>8.2f}% "
                         f"{x.get('max_drawdown', 0) * 100:>9.2f}% {x.get('sharpe', 0):>7.2f} {x.get('dsr', 0):>9.2f} "
                         f"{x.get('annual_turnover', 0) * 100:>8.0f}% {len(r.trades):>7}")
            print(lines[-1], flush=True)
        lines.append("")
    txt = "\n".join(lines) + "\n"
    Path(args.out).write_text(txt)
    print(txt)
