"""Performance statistics, including the Deflated Sharpe Ratio.

Bailey & López de Prado's Deflated Sharpe Ratio (DSR) estimates the probability
that a strategy's Sharpe ratio is genuinely above zero after correcting for
(1) how many variants you tried before picking this one and (2) fat tails.
A DSR below ~0.95 means "this could easily be luck". Be honest about n_trials:
every config tweak you backtested counts as a trial.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, skew

EMC = 0.5772156649015329


def max_drawdown(equity: pd.Series) -> float:
    if equity.empty:
        return 0.0
    return float((equity / equity.cummax() - 1).min())


def deflated_sharpe(returns: pd.Series, n_trials: int = 1) -> dict:
    r = returns.dropna()
    T = len(r)
    if T < 30 or r.std() == 0:
        return {"sr_period": float("nan"), "psr": float("nan"), "dsr": float("nan"), "sr0": float("nan")}
    sr = r.mean() / r.std(ddof=1)
    g3 = float(skew(r))
    g4 = float(kurtosis(r, fisher=False))
    denom = math.sqrt(max(1e-12, 1 - g3 * sr + (g4 - 1) / 4 * sr ** 2))
    psr = float(norm.cdf(sr * math.sqrt(T - 1) / denom))
    if n_trials > 1:
        sr_var = (1 - g3 * sr + (g4 - 1) / 4 * sr ** 2) / (T - 1)
        sr0 = math.sqrt(sr_var) * ((1 - EMC) * norm.ppf(1 - 1 / n_trials)
                                   + EMC * norm.ppf(1 - 1 / (n_trials * math.e)))
    else:
        sr0 = 0.0
    dsr = float(norm.cdf((sr - sr0) * math.sqrt(T - 1) / denom))
    return {"sr_period": float(sr), "psr": psr, "dsr": dsr, "sr0": float(sr0)}


def perf_stats(equity: pd.Series, bench: pd.Series | None = None, periods: int = 252,
               n_trials: int = 1, turnover: float | None = None) -> dict:
    equity = equity.dropna()
    r = equity.pct_change().dropna()
    if len(r) < 2:
        return {}
    years = len(r) / periods
    cagr = (equity.iloc[-1] / equity.iloc[0]) ** (1 / max(years, 1e-9)) - 1
    vol = r.std() * math.sqrt(periods)
    down = r[r < 0].std() * math.sqrt(periods)
    mdd = max_drawdown(equity)
    out = {
        "start": str(equity.index[0].date()), "end": str(equity.index[-1].date()),
        "years": round(years, 2), "total_return": float(equity.iloc[-1] / equity.iloc[0] - 1),
        "cagr": float(cagr), "volatility": float(vol),
        "sharpe": float(r.mean() / r.std() * math.sqrt(periods)) if r.std() > 0 else float("nan"),
        "sortino": float(r.mean() * periods / down) if down and down > 0 else float("nan"),
        "max_drawdown": mdd, "calmar": float(cagr / abs(mdd)) if mdd < 0 else float("nan"),
        "hit_rate_daily": float((r > 0).mean()),
        "worst_day": float(r.min()), "best_day": float(r.max()),
    }
    out.update({f"{k}": v for k, v in deflated_sharpe(r, n_trials).items() if k in ("psr", "dsr")})
    if turnover is not None:
        out["annual_turnover"] = float(turnover)
    if bench is not None and len(bench.dropna()) > 2:
        b = bench.reindex(equity.index).ffill().dropna()
        br = b.pct_change().dropna()
        bc = (b.iloc[-1] / b.iloc[0]) ** (1 / max(len(br) / periods, 1e-9)) - 1
        joined = pd.concat([r, br], axis=1, join="inner").dropna()
        beta = float(np.cov(joined.iloc[:, 0], joined.iloc[:, 1])[0, 1] / joined.iloc[:, 1].var()) \
            if len(joined) > 10 else float("nan")
        active = joined.iloc[:, 0] - joined.iloc[:, 1]
        out.update({
            "bench_cagr": float(bc), "excess_cagr": float(cagr - bc), "beta": beta,
            "info_ratio": float(active.mean() / active.std() * math.sqrt(periods)) if active.std() > 0 else float("nan"),
            "bench_max_drawdown": max_drawdown(b),
        })
    return out


def fmt_stats(s: dict) -> str:
    pct = {"total_return", "cagr", "volatility", "max_drawdown", "hit_rate_daily", "worst_day", "best_day",
           "bench_cagr", "excess_cagr", "bench_max_drawdown", "annual_turnover"}
    lines = []
    for k, v in s.items():
        if isinstance(v, float):
            lines.append(f"  {k:<20} {v:>10.2%}" if k in pct else f"  {k:<20} {v:>10.2f}")
        else:
            lines.append(f"  {k:<20} {v!s:>10}")
    return "\n".join(lines)
