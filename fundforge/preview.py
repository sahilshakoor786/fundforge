"""`preview`: what each market would buy right now with the live settings (no orders placed)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import Config
from .pipeline import Pipeline, compute_targets, funds_of, risk_exposure, strategy_cfg


def cmd_preview(cfg: Config, args) -> None:
    L = ["=== preview (no orders) ==="]
    for m in [m for m in ("NSE", "US", "HK") if cfg.get(f"markets.{m}.enabled")]:
        sm = strategy_cfg(cfg, m)
        pat = sm.get("pattern")
        if not pat:
            L.append(f"{m}: uses the AI model (unchanged), see the next rebalance")
            continue
        st = Pipeline(cfg).build(m)
        d = st.dates[-1]
        if funds_of(cfg, m):
            sc = pd.Series(1.0, index=list(funds_of(cfg, m)))
        elif pat == "ai_monthly":
            from .backtest.strategy_lab import ai_scores_now
            sc = ai_scores_now(st.panel, st.bench, st.eligible).rank(pct=True)
        else:
            from .backtest.pattern_lab import scores as pattern_scores
            sc = pattern_scores(st.panel, st.bench, only={pat})[pat].iloc[-1].dropna().rank(pct=True)
        eq = float(cfg.market(m).get("starting_capital", 0))
        t, table, _ = compute_targets(st, d, sc, set(), cfg, equity=eq)
        control = sm.get("risk_control", "brake")
        L.append(f"{m} ({d.date()}): picker {pat}, risk rule {control}, invested share "
                 f"{risk_exposure(st, d, control):.0%}, {len(sc)} stocks scored")
        px = st.panel["close"].iloc[-1]
        for tk, w in sorted(t.items(), key=lambda x: -x[1]):
            from .data.lots import lots_for
            lot, p1 = lots_for(cfg, m)[tk], float(px.get(tk, float("nan")))
            ok = bool(cfg.market(m).get("allow_fractional")) or w * eq >= lot * p1
            L.append(f"   BUY {tk:<14} weight {w:.0%}  price {p1:,.2f}  lot {lot}" + ("" if ok else
                     f"  -> CAN'T AFFORD: one lot costs {lot * p1:,.0f}"))
        L.append("   top 10 by score: " + ", ".join(
            f"{tk}{' (' + f + ')' if f else ''}" for tk, f in table["flags"].head(10).items()))
    txt = "\n".join(L) + "\n"
    Path(args.out).write_text(txt)
    print(txt)
