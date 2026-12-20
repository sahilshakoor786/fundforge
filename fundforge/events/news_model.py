"""News-reaction model: learns from history how prices moved after headlines.

`news-model` command (runs on the server):
  1. collect headlines for every company the bot follows (US, India, Hong Kong):
     GDELT (worldwide news, ~3 months back), Google News RSS (month by month, up to 5 years),
     plus every headline the bot has already stored in its own news table
  2. label each (company, day) with what the stock actually did after the first
     moment we could have traded: return minus the index, 1 and 3 days later
  3. train a model on the words of the headlines + the event type (CEO exit,
     contract, results, ...) + how much news there was ("buzz") + recent price move
  4. test it only on the most recent 30% of days it never saw while learning,
     and report whether trading on it would have made money after costs

Nothing here trades. The event trader only uses the model if this test passes.
"""
from __future__ import annotations

import json
import logging
import math
import re
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import quote_plus

import numpy as np
import pandas as pd
import requests

from ..data.universe import UNIVERSES
from .classify import classify, kind_bucket
from .study import BENCH, COST_ROUND_TRIP, entry_index

log = logging.getLogger(__name__)
UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36"}
MARKET_TZ = {"NSE": "Asia/Kolkata", "US": "America/New_York", "HK": "Asia/Hong_Kong"}
MARKET_UNIVERSE = {"NSE": "nse_large", "US": "us_large", "HK": "hk_china"}
GN_REGION = {"NSE": ("en-IN", "IN", "IN:en"), "US": ("en-US", "US", "US:en"), "HK": ("en-HK", "HK", "HK:en")}
KINDS = ["order_win", "gov_contract", "partnership", "partnership_big_name", "approval", "results_good",
         "results_bad", "upgrade", "downgrade", "buyback", "legal_trouble", "mgmt_exit", "mgmt_return",
         "accident", "acquisition_target"]
BENCH_ALL = dict(BENCH, HK="^HSI")
COST = dict(COST_ROUND_TRIP, HK=0.0030)


def _clean(name: str) -> str:
    n = re.sub(r"\b(ltd|limited|inc|corp|corporation|plc|holdings?|group|co)\b\.?", "", name, flags=re.I)
    return " ".join(n.replace("&", "and").split())


# ------------------------------------------------------------------ collection
def gdelt(query: str, start: datetime, end: datetime) -> list[dict]:
    params = {"query": f'"{query}" sourcelang:english', "mode": "ArtList", "format": "json", "maxrecords": 250,
              "startdatetime": start.strftime("%Y%m%d%H%M%S"), "enddatetime": end.strftime("%Y%m%d%H%M%S"),
              "sort": "DateDesc"}
    try:
        for attempt in range(3):     # GDELT asks for at most one request every 5 seconds
            r = requests.get("https://api.gdeltproject.org/api/v2/doc/doc", params=params, headers=UA, timeout=40)
            if r.status_code != 429:
                break
            time.sleep(15 * (attempt + 1))
        if r.status_code != 200 or not r.text.lstrip().startswith("{"):
            return []
        out = []
        for a in r.json().get("articles", []):
            try:
                ts = datetime.strptime(a["seendate"], "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
            except Exception:
                continue
            out.append({"ts": ts, "title": a.get("title", ""), "source": "gdelt:" + a.get("domain", "")})
        return out
    except Exception as e:
        log.debug("gdelt failed %s: %s", query, e)
        return []


class Blocked(Exception):
    """The news site keeps refusing us: stop asking (never work around a block)."""


def google_news(query: str, market: str, after: date, before: date) -> list[dict]:
    """Google News search for one month. Its dates are DAY-ONLY (midnight US Pacific);
    build_dataset() moves them to the end of that day so no trade uses news before it existed."""
    import feedparser

    hl, gl, ceid = GN_REGION[market]
    q = f'"{query}" after:{after.isoformat()} before:{before.isoformat()}'
    url = f"https://news.google.com/rss/search?q={quote_plus(q)}&hl={hl}&gl={gl}&ceid={ceid}"
    text = None
    for wait in (60, 180, 600):
        try:
            r = requests.get(url, headers=UA, timeout=30)
        except Exception:
            time.sleep(10)
            continue
        if r.status_code == 200 and "<rss" in r.text[:500]:
            text = r.text
            break
        if r.status_code in (429, 503) or r.status_code == 200:
            log.info("google news is slowing us down (HTTP %s): waiting %ss", r.status_code, wait)
            time.sleep(wait)
            continue
        return []
    if text is None:
        raise Blocked("google news keeps refusing")
    out = []
    for e in feedparser.parse(text).entries[:100]:
        pub = e.get("published_parsed")
        if not pub:
            continue
        title = e.get("title", "")
        title = re.sub(r"\s+-\s+[^-]{2,40}$", "", title)   # drop " - Publisher" suffix
        out.append({"ts": datetime(*pub[:6], tzinfo=timezone.utc), "title": title, "source": "google_news"})
    return out


def collect(cfg, months: int = 3, path: Path | None = None, pause: float = 4.0) -> pd.DataFrame:
    """Headlines for every followed company, `months` back (GDELT only reaches ~3 months).
    Saves progress after each company, so a restart carries on where it stopped."""
    path = path or Path(cfg.resolve(cfg.get("data.cache_dir", "data/cache"))).parent / "news_history.csv"
    part = path.with_name("news_collect_partial.csv")
    done_f = path.with_name("news_collect_done.txt")
    done = set(done_f.read_text().split()) if done_f.exists() else set()
    end = datetime.now(timezone.utc)
    blocked = False
    for m in ("US", "NSE", "HK"):
        if not cfg.get(f"markets.{m}.enabled") or blocked:
            continue
        for ticker, name in UNIVERSES[MARKET_UNIVERSE[m]].items():
            key = f"{m}|{ticker}|{months}|{end:%Y-%m}"
            if key in done:
                continue
            q = _clean(name)
            rows: list[dict] = []
            try:
                for k in range(months):
                    w_end = end - timedelta(days=30 * k)
                    w_start = w_end - timedelta(days=30)
                    if k < 3:                      # GDELT's search only covers the last ~3 months
                        for it in gdelt(q, w_start, w_end):
                            rows.append(dict(it, ticker=ticker, market=m))
                        time.sleep(pause)
                    for it in google_news(q, m, w_start.date(), w_end.date()):
                        rows.append(dict(it, ticker=ticker, market=m))
                    time.sleep(pause / 2)
            except Blocked as e:
                log.warning("%s: stopping collection, training on what we have", e)
                blocked = True
            if rows:
                pd.DataFrame(rows).to_csv(part, mode="a", header=not part.exists(), index=False)
            if blocked:
                break
            done.add(key)
            with open(done_f, "a") as f:
                f.write(key + "\n")
            log.info("news history %s %s: %d headlines (%d months)", m, ticker, len(rows), months)
    frames = [pd.read_csv(path)] if path.exists() else []
    if part.exists():
        frames.append(pd.read_csv(part, on_bad_lines="skip"))
    extra: list[dict] = []
    try:   # headlines the bot stored itself
        from ..storage import Store
        st = Store(cfg.resolve(cfg.get("db_path")))
        own = st.query_df("SELECT ticker, market, published AS ts, title, source FROM news")
        extra += own.to_dict("records")
    except Exception as e:
        log.info("no stored news to add: %s", e)
    try:   # headlines the news-event trader saw live: use the moment it saw them
        from ..storage import Store
        ev = Store(cfg.resolve(cfg.get("events.db_path", "data/events_paper.db")))
        live = ev.query_df("SELECT ticker, market, COALESCE(seen_at, ts) AS ts, title, 'live' AS source FROM news_live")
        extra += live.to_dict("records")
    except Exception as e:
        log.info("no live headlines to add: %s", e)
    if extra:
        frames.append(pd.DataFrame(extra))
    if not frames:
        return pd.DataFrame(columns=["ticker", "market", "ts", "title", "source"])
    df = pd.concat(frames, ignore_index=True)
    df["ts"] = pd.to_datetime(df["ts"], utc=True, errors="coerce", format="mixed")
    df = df.dropna(subset=["ts", "title"])
    df["key"] = df["ticker"] + "|" + df["title"].astype(str).str.lower().str.replace(r"[^a-z0-9 ]", "", regex=True).str.slice(0, 90)
    df = df.sort_values("ts").drop_duplicates("key", keep="first").drop(columns="key")
    df.to_csv(path, index=False)
    if part.exists() and not blocked:
        part.unlink()
    return df


def safe_time(news: pd.DataFrame) -> pd.Series:
    """When we could first have known each headline. Google News gives only the day
    (stamped midnight US Pacific), so assume it came at the END of that day."""
    ts = news["ts"]
    if "source" not in news:
        return ts
    day_only = news["source"].astype(str).str.contains("google") & (ts.dt.minute == 0) & (ts.dt.second == 0)
    return ts.where(~day_only, ts + pd.Timedelta(days=1))


# ------------------------------------------------------------------ dataset
def build_dataset(news: pd.DataFrame, prices: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per (ticker, first tradable day): all headlines seen before that open."""
    recs = []
    for (m, t), g in news.groupby(["market", "ticker"]):
        px = prices.get(t)
        bx = prices.get(BENCH_ALL[m])
        if px is None or bx is None or len(px) < 40:
            continue
        b = bx.reindex(px.index).ffill()
        idx = px.index
        local = safe_time(g).dt.tz_convert(MARKET_TZ[m]).dt.tz_localize(None)
        g = g.assign(entry=[entry_index(idx, ts, m, False) for ts in local])
        g = g.dropna(subset=["entry"])
        o, c, v = px["open"].values, px["close"].values, px["volume"].values
        bo, bc = b["open"].values, b["close"].values
        counts = g.groupby("entry").size()
        base_buzz = counts.rolling(20, min_periods=1).mean().shift(1).fillna(1.0)
        for e, h in g.groupby("entry"):
            i = int(e)
            if i < 21 or i + 3 >= len(idx) or not (o[i] > 0 and c[i - 1] > 0 and bo[i] > 0):
                continue
            titles = h["title"].astype(str).tolist()
            evs = [classify(x) for x in titles]
            row = {"market": m, "ticker": t, "date": idx[i], "text": " || ".join(titles[:20]),
                   "n": len(titles), "buzz": len(titles) / max(float(base_buzz.get(e, 1.0)), 1.0),
                   "gap": (o[i] / c[i - 1] - 1) - (bo[i] / bc[i - 1] - 1),
                   "mom5": c[i - 1] / c[i - 6] - 1, "mom20": c[i - 1] / c[i - 21] - 1,
                   "liq": math.log1p(np.nanmean(c[i - 20:i] * v[i - 20:i])),
                   "ar1": (c[i] / o[i] - 1) - (bc[i] / bo[i] - 1),
                   "ar3": (c[i + 2] / o[i] - 1) - (bc[i + 2] / bo[i] - 1)}
            for k in KINDS:
                row[f"k_{k}"] = sum(1 for ev in evs if ev and kind_bucket(ev.kind) == k)
            row["net_dir"] = sum(ev.direction for ev in evs if ev)
            recs.append(row)
    return pd.DataFrame(recs).sort_values("date").reset_index(drop=True) if recs else pd.DataFrame()


# ------------------------------------------------------------------ model
DENSE = ["buzz", "gap", "mom5", "mom20", "liq", "net_dir", "n"] + [f"k_{k}" for k in KINDS]


def _features(df: pd.DataFrame, fit_scaler=None):
    from scipy import sparse
    from sklearn.feature_extraction.text import HashingVectorizer
    from sklearn.preprocessing import StandardScaler

    hv = HashingVectorizer(n_features=2 ** 17, ngram_range=(1, 2), alternate_sign=False, norm="l2",
                           stop_words="english", dtype=np.float32)
    Xt = hv.transform(df["text"].str.lower())
    D = df[DENSE].astype(float).replace([np.inf, -np.inf], 0).fillna(0)
    D["buzz"] = np.log1p(D["buzz"].clip(0, 50))
    D["n"] = np.log1p(D["n"])
    for mkt in ("US", "NSE", "HK"):
        D[f"m_{mkt}"] = (df["market"] == mkt).astype(float)
    scaler = fit_scaler or StandardScaler().fit(D.values)
    Xd = sparse.csr_matrix(scaler.transform(D.values))
    return sparse.hstack([Xt, Xd]).tocsr(), scaler


def train_eval(ds: pd.DataFrame, test_frac: float = 0.3) -> tuple[dict, object]:
    from scipy.stats import spearmanr
    from sklearn.linear_model import Ridge

    ds = ds.dropna(subset=["ar1", "ar3"]).copy()
    days = np.sort(ds["date"].unique())
    cut = days[int(len(days) * (1 - test_frac))]
    tr, te = ds[ds.date < cut], ds[ds.date >= cut]
    out = {"rows": len(ds), "train_rows": len(tr), "test_rows": len(te),
           "train_period": f"{tr.date.min():%Y-%m-%d} to {tr.date.max():%Y-%m-%d}" if len(tr) else "",
           "test_period": f"{te.date.min():%Y-%m-%d} to {te.date.max():%Y-%m-%d}" if len(te) else ""}
    if len(tr) < 300 or len(te) < 100:
        out["verdict"] = "not enough history yet to train and test fairly"
        return out, None
    res = {}
    models = {}
    Xtr, scaler = _features(tr)          # built once: 5 years of text is big for a 1 GB server
    Xte, _ = _features(te, scaler)
    for target in ("ar1", "ar3"):
        y = tr[target].clip(-0.1, 0.1).values
        mdl = Ridge(alpha=3.0, solver="sag", max_iter=2000, random_state=0).fit(Xtr, y)
        p = mdl.predict(Xte)
        ic = spearmanr(p, te[target]).correlation
        # baseline: event-type direction only
        base_ic = spearmanr(te["net_dir"], te[target]).correlation
        q = pd.qcut(pd.Series(p).rank(method="first"), 10, labels=False)
        top = te[target].values[q.values == 9]
        bot = te[target].values[q.values == 0]
        cost = te["market"].map(COST).values
        cost_top = cost[q.values == 9].mean()
        res[target] = {"test_ic": ic, "baseline_event_type_ic": base_ic,
                       "top10_avg_after_cost": float(np.mean(top) - cost_top), "top10_hit": float(np.mean(top > 0)),
                       "bottom10_avg": float(np.mean(bot)), "n_top": int(len(top))}
        # per market
        for mkt in ("US", "NSE", "HK"):
            sel = (te["market"] == mkt).values
            if sel.sum() >= 50:
                res[target][f"ic_{mkt}"] = spearmanr(p[sel], te[target].values[sel]).correlation
        models[target] = (mdl, scaler)
    out["results"] = res
    t3 = res["ar3"]
    ok = (t3["test_ic"] > 0.03 and t3["top10_avg_after_cost"] > 0.002) or \
         (res["ar1"]["test_ic"] > 0.03 and res["ar1"]["top10_avg_after_cost"] > 0.001)
    out["verdict"] = ("PASS: the model's top picks beat the index after costs on unseen days"
                      if ok else "FAIL: no reliable edge on unseen days yet")
    out["pass"] = bool(ok)
    return out, models


def report_text(meta: dict, out: dict, ds: pd.DataFrame) -> str:
    L = ["=== news-model v2 ===", "timing: Google News gives only the day, so each headline counts from the END of its day", f"run: {meta['run']}", f"headlines collected: {meta['headlines']}",
         f"company-days with news and prices: {out.get('rows')}",
         f"learned on: {out.get('train_period')} ({out.get('train_rows')} rows)",
         f"tested on (never seen while learning): {out.get('test_period')} ({out.get('test_rows')} rows)", "",
         "test_ic = how well the model ranked what happened next (0 = guessing, 0.05+ = useful).",
         "top10 = the 10% of company-days the model liked most: average return vs the index, after costs.", ""]
    for tgt, r in (out.get("results") or {}).items():
        days = "1 day" if tgt == "ar1" else "3 days"
        L.append(f"-- holding {days} --")
        for k, v in r.items():
            L.append(f"  {k:<28} {v:+.4f}" if isinstance(v, float) else f"  {k:<28} {v}")
    L.append("")
    L.append(f"VERDICT: {out.get('verdict')}")
    if len(ds):
        L.append("")
        L.append("Average next-day move (vs index) by event type in the headlines (all history):")
        for k in KINDS:
            s = ds[ds[f"k_{k}"] > 0]
            if len(s) >= 15:
                L.append(f"  {k:<22} n={len(s):>5}  gap {s.gap.mean() * 100:+.2f}%  1d {s.ar1.mean() * 100:+.2f}%  "
                         f"3d {s.ar3.mean() * 100:+.2f}%")
    return "\n".join(L) + "\n"


def cmd_news_model(cfg, args) -> None:
    import joblib

    from ..data.prices import YFinanceProvider

    data = Path(cfg.resolve(cfg.get("data.cache_dir", "data/cache"))).parent
    news = collect(cfg, months=args.months) if not args.no_collect else pd.read_csv(
        data / "news_history.csv", parse_dates=["ts"])
    news["ts"] = pd.to_datetime(news["ts"], utc=True, errors="coerce")
    print(f"headlines: {len(news)}  by market: {news.market.value_counts().to_dict()}")
    prov = YFinanceProvider(Path(cfg.resolve(cfg.get("data.cache_dir", "data/cache"))), chunk=40, pause_s=1.0)
    start = (news.ts.min() - pd.Timedelta(days=60)).date()
    tickers = sorted(news.ticker.unique()) + list(set(BENCH_ALL.values()))
    prices = prov.history(tickers, start)
    ds = build_dataset(news, prices)
    if len(ds):
        ds.to_csv(data / "news_dataset.csv", index=False)
    out, models = train_eval(ds) if len(ds) else ({"verdict": "no data"}, None)
    if models:
        (data / "models").mkdir(exist_ok=True)
        joblib.dump({"models": models, "pass": out.get("pass"), "trained": datetime.now().isoformat()},
                    data / "models" / "news_model.joblib")
    meta = {"run": datetime.now().strftime("%Y-%m-%d %H:%M"), "headlines": len(news)}
    txt = report_text(meta, out, ds)
    Path(args.out).write_text(txt)
    print(txt)
