"""`strategy-lab`: a fair head-to-head of ways to pick stocks, to decide what the bot should use.

Everything is tested the same way: the same fair stock lists (real past S&P 500 members for the US;
for NSE/HK only the then-most-traded stocks), a rebalance at each month-end into the top 10
(bought at the next day's close), real costs, and the same months for every method.

Pickers
  momentum   6- and 12-month return divided by jumpiness (NSE's momentum index method)
  ai         an AI model (gradient-boosted trees) that learns each year, from past years only, how to
             combine 25 measures of each stock (returns, jumpiness, volume, gaps, size, ...)
Risk controls on top (the rest sits in cash)
  plain      always fully invested
  vol        never take more risk than the index: invest index jumpiness / portfolio jumpiness (max 100%)
             (research: scaling momentum by its risk cuts crashes)
  trend      invest only when the index is above its 200-day average
  brake      the bot's current brake (less money when the market is falling and jumpy)

Rule set BEFORE the results, per market:
  a method qualifies if it beat the index in BOTH halves of the test years after costs, and its
  worst fall was no more than 5 points deeper than the index's. The winner is the qualifier with the
  best Sharpe (return per unit of jumpiness). The bot switches to it in NSE and US, where the current
  bot lost to the index in its 5-year backtest. In HK it switches only if the winner also beats the
  current HK bot's 10.7% a year.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import Config
from ..models.regime import regime_exposure
from .pattern_lab import COST_PER_SIDE, _month_ends, market_data
from .pattern_lab import scores as pattern_scores
from .pattern_miner import MarketBook, month_features

VERSION = "strategy-lab v1"
TOP_N = 10
TEST_FROM = pd.Timestamp("2018-12-31")          # the AI needs two years to learn first
CURRENT_HK_YEARLY = 0.1069


def _make_model(seed: int = 0):
    try:
        from lightgbm import LGBMRegressor
        return LGBMRegressor(n_estimators=200, learning_rate=0.05, num_leaves=7, min_child_samples=200,
                             subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=seed, verbose=-1)
    except Exception:                                     # pragma: no cover
        from sklearn.ensemble import HistGradientBoostingRegressor
        return HistGradientBoostingRegressor(max_leaf_nodes=7, min_samples_leaf=200, random_state=seed)


def _xy(book: MarketBook) -> tuple[np.ndarray, np.ndarray, list[str]]:
    names = sorted(book.ranks)
    X = np.stack([book.ranks[k] for k in names], axis=2)          # months x stocks x features
    fwd = np.where(book.avail, book.fwd, np.nan)
    y = pd.DataFrame(fwd).rank(axis=1, pct=True).to_numpy()       # next month's rank among buyable stocks
    return X, y, names


def _fit(X: np.ndarray, y: np.ndarray, train: np.ndarray, seed: int = 0):
    Xt = X[train].reshape(-1, X.shape[2])
    yt = y[train].reshape(-1)
    ok = np.isfinite(yt) & np.isfinite(Xt).all(axis=1)
    if ok.sum() < 500:
        return None
    return _make_model(seed).fit(Xt[ok], yt[ok])


def _known_before(me: pd.DatetimeIndex, when: pd.Timestamp) -> np.ndarray:
    """Months whose next-month result was fully known at `when` (one month + a few days earlier)."""
    return np.where(me <= when - pd.DateOffset(months=1) - pd.Timedelta(days=3))[0]


def ai_scores(book: MarketBook, min_train_months: int = 24, seed: int = 0) -> np.ndarray:
    """Walk-forward: for each calendar year, train only on months whose result was already known
    at the year's first month-end, then score that year."""
    X, y, _ = _xy(book)
    out = np.full(y.shape, np.nan)
    me = book.me
    for year in sorted(set(me.year)):
        test = np.where(me.year == year)[0]
        if not len(test):
            continue
        train = _known_before(me, me[test[0]])
        if len(train) < min_train_months:
            continue
        model = _fit(X, y, train, seed)
        if model is None:
            continue
        for i in test:
            xi = X[i]
            good = book.avail[i] & np.isfinite(xi).all(axis=1)
            if good.any():
                out[i, good] = model.predict(xi[good])
    return out


def ai_scores_now(panel: dict, bench: pd.Series, eligible: pd.DataFrame, cost: float = 0.002) -> pd.Series:
    """Live: learn from all months whose result is known by today, score today's buyable stocks."""
    me, feats, fwd = month_features(panel, bench, include_last=True)
    avail = eligible.reindex(me).reindex(columns=fwd.columns).fillna(False).astype(bool)
    avail.iloc[-1] = eligible.iloc[-1].reindex(fwd.columns).fillna(False).astype(bool).to_numpy()
    book = MarketBook(me, feats, fwd, avail, cost)
    book.avail[-1] = avail.iloc[-1].to_numpy()          # today: buyable even though its result is unknown
    X, y, _ = _xy(book)
    model = _fit(X, y, _known_before(me, me[-1]))
    if model is None:
        return pd.Series(dtype=float)
    xi = X[-1]
    good = book.avail[-1] & np.isfinite(xi).all(axis=1)
    return pd.Series(model.predict(xi[good]), index=fwd.columns[good])


def run(book: MarketBook, score: np.ndarray, scale: np.ndarray, cost: float) -> np.ndarray:
    """Monthly return of top-N picks, scaled by `scale` (rest in cash), after costs."""
    s = np.where(book.avail & np.isfinite(score), score, -np.inf)
    picks = np.argpartition(-s, TOP_N - 1, axis=1)[:, :TOP_N]
    ok = np.take_along_axis(s, picks, axis=1) > -np.inf
    ret = np.where(ok, np.take_along_axis(book.fwd, picks, axis=1), np.nan)
    port = np.nanmean(np.where(ok.any(axis=1, keepdims=True), ret, np.nan), axis=1)
    held = [set(p[o]) for p, o in zip(picks, ok)]
    out = np.full(len(port), np.nan)
    prev_w = {}
    for i in range(len(port)):
        if ok[i].sum() < TOP_N or not np.isfinite(port[i]):
            prev_w = {}
            continue
        w = {t: scale[i] / TOP_N for t in held[i]}
        trade = sum(abs(w.get(t, 0) - prev_w.get(t, 0)) for t in set(w) | set(prev_w))
        out[i] = scale[i] * port[i] - trade * cost
        prev_w = w
    return out


def port_vol(panel_close: pd.DataFrame, pos: list[int], picks_score: np.ndarray, avail: np.ndarray,
             days: int = 63) -> np.ndarray:
    """Ex-ante yearly jumpiness of each month's top-N picks held equally (past `days` daily returns)."""
    r = panel_close.pct_change(fill_method=None).to_numpy()
    out = np.full(len(pos), np.nan)
    for i, p in enumerate(pos):
        s = np.where(avail[i] & np.isfinite(picks_score[i]), picks_score[i], -np.inf)
        if np.isfinite(s).sum() < TOP_N:
            continue
        idx = np.argpartition(-s, TOP_N - 1)[:TOP_N]
        window = r[max(0, p - days + 1):p + 1][:, idx]
        ew = np.nanmean(window, axis=1)
        out[i] = np.nanstd(ew, ddof=1) * math.sqrt(252)
    return out


def metrics(x: pd.Series, bench: pd.Series) -> dict:
    x, b = x.dropna(), bench.reindex(x.dropna().index)
    yrs = len(x) / 12
    cagr = (1 + x).prod() ** (1 / yrs) - 1
    bc = (1 + b).prod() ** (1 / yrs) - 1
    eq = (1 + x).cumprod()
    dd = float((eq / eq.cummax() - 1).min())
    beq = (1 + b).cumprod()
    bdd = float((beq / beq.cummax() - 1).min())
    sharpe = x.mean() / x.std() * math.sqrt(12) if x.std() > 0 else 0.0
    h = len(x) // 2
    halves = []
    for a, z in ((0, h), (h, len(x))):
        y2 = (z - a) / 12
        halves.append(((1 + x.iloc[a:z]).prod() ** (1 / y2)) - ((1 + b.iloc[a:z]).prod() ** (1 / y2)))
    return {"yearly": cagr, "index_yearly": bc, "sharpe": sharpe, "worst_fall": dd, "index_worst_fall": bdd,
            "half1_vs_index": halves[0], "half2_vs_index": halves[1], "months": len(x),
            "from": str(x.index[0].date()), "to": str(x.index[-1].date())}


def qualifies(r: dict) -> bool:
    return r["half1_vs_index"] > 0 and r["half2_vs_index"] > 0 and r["worst_fall"] >= r["index_worst_fall"] - 0.05


def cmd_strategy_lab(cfg: Config, args) -> None:
    markets = [m for m in ("NSE", "US", "HK") if cfg.get(f"markets.{m}.enabled")]
    L = [f"=== {VERSION} ===",
         "Fair head-to-head: same stock lists, month-end top 10, real costs, same test months for every method.",
         "Qualify = beat the index in BOTH halves after costs, worst fall at most 5 points deeper than the index.",
         "Winner = best Sharpe among qualifiers. NSE/US switch to it; HK only if it also beats 10.7%/yr.", ""]
    rows = []
    for m in markets:
        panel, bench, elig = market_data(cfg, m, int(getattr(args, "years", 11)))
        me, feats, fwd = month_features(panel, bench)
        avail = elig.reindex(me).fillna(False).astype(bool)
        book = MarketBook(me, feats, fwd, avail, COST_PER_SIDE[m])
        idx = panel["close"].index
        pos = [p for p in _month_ends(idx) if p + 1 < len(idx)]
        bb = bench.reindex(idx).ffill().iloc[[p + 1 for p in pos]].to_numpy()
        bfwd = np.full(len(pos), np.nan)
        bfwd[:-1] = bb[1:] / bb[:-1] - 1
        bser = pd.Series(bfwd, index=me)
        # risk controls, all from data known at each month-end
        bret = bench.pct_change(fill_method=None)
        ivol = (bret.rolling(252, min_periods=200).std() * math.sqrt(252)).reindex(me).to_numpy()
        trend = (bench >= bench.rolling(200, min_periods=150).mean()).reindex(me).fillna(True).to_numpy(float)
        brake, _ = regime_exposure(bench, cfg.get("strategy.regime", {}) or {})
        brake = brake.reindex(me).fillna(1.0).to_numpy(float)
        mom = pattern_scores(panel, bench, only={"momentum_nse"})["momentum_nse"].reindex(me).to_numpy()
        ai = ai_scores(book)
        cost = COST_PER_SIDE[m]
        test = me >= TEST_FROM
        res = {"index": bser.where(test)}
        ones = np.ones(len(me))
        for pname, sc in (("momentum", mom), ("ai", ai)):
            pv = port_vol(panel["close"], pos, sc, book.avail)
            volscale = np.clip(np.nan_to_num(ivol / pv, nan=1.0), 0.0, 1.0)
            for rname, scale in (("plain", ones), ("vol", volscale), ("trend", trend), ("brake", brake)):
                res[f"{pname}+{rname}"] = pd.Series(run(book, sc, scale, cost), index=me).where(test)
        common = pd.concat(res, axis=1).dropna().index
        L.append(f"{m}: {panel['close'].shape[1]} stocks, test {common[0].date()} to {common[-1].date()} "
                 f"({len(common)} months)")
        L.append(f"  {'method':<16} {'yearly':>7} {'index':>7} {'1st half':>9} {'2nd half':>9} "
                 f"{'Sharpe':>6} {'worst fall':>10}  verdict")
        mrows = []
        for name, ser in res.items():
            r = metrics(ser.reindex(common), bser.reindex(common))
            r.update({"market": m, "method": name, "qualifies": name != "index" and qualifies(r)})
            mrows.append(r)
        quals = [r for r in mrows if r["qualifies"]]
        win = max(quals, key=lambda r: r["sharpe"]) if quals else None
        if win and m == "HK" and win["yearly"] < CURRENT_HK_YEARLY:
            win = None
        for r in mrows:
            r["winner"] = bool(win is not None and r["method"] == win["method"])
            tag = "WINNER" if r["winner"] else ("qualifies" if r["qualifies"] else "-")
            L.append(f"  {r['method']:<16} {r['yearly'] * 100:>6.1f}% {r['index_yearly'] * 100:>6.1f}% "
                     f"{r['half1_vs_index'] * 100:>+8.1f}% {r['half2_vs_index'] * 100:>+8.1f}% "
                     f"{r['sharpe']:>6.2f} {r['worst_fall'] * 100:>9.1f}%  {tag}")
        L.append(f"  -> {m}: " + (f"switch to {win['method']}" if win else "keep the current bot"))
        L.append("")
        rows += mrows
        print("\n".join(L[-(len(mrows) + 4):]), flush=True)
    txt = "\n".join(L) + "\n"
    Path(args.out).write_text(txt)
    pd.DataFrame(rows).to_csv(Path(args.out).with_suffix(".csv"), index=False)
    print(txt)
