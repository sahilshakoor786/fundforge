"""Free news ingestion: Google News RSS, Yahoo Finance RSS and the GDELT DOC 2.0 API.

All sources are keyless. Every headline is scored for sentiment and promotional
("pump") language before it is stored, and duplicates are dropped by URL.
"""
from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from urllib.parse import quote_plus

import numpy as np
import pandas as pd
import requests

from ..features.sentiment import get_sentiment_model, promo_score

log = logging.getLogger(__name__)
UA = {"User-Agent": "Mozilla/5.0 (FundForge research bot)"}

REGION = {  # Google News edition per market
    "NSE": ("en-IN", "IN", "IN:en"),
    "US": ("en-US", "US", "US:en"),
    "HK": ("en-HK", "HK", "HK:en"),
}


def _clean_query(name: str) -> str:
    return name.replace("&", "and").replace("'", "")


class NewsFetcher:
    def __init__(self, sources: list[str] | None = None, timeout: int = 15, pause_s: float = 1.0):
        self.sources = sources or ["google_news", "yahoo_rss", "gdelt"]
        self.timeout = timeout
        self.pause_s = pause_s

    # ---- individual sources -------------------------------------------------
    def google_news(self, query: str, market: str, days: int = 3) -> list[dict]:
        import feedparser

        hl, gl, ceid = REGION.get(market, REGION["US"])
        url = (f"https://news.google.com/rss/search?q={quote_plus(query)}+when:{days}d"
               f"&hl={hl}&gl={gl}&ceid={ceid}")
        feed = feedparser.parse(url, request_headers=UA)
        items = []
        for e in feed.entries[:40]:
            pub = e.get("published_parsed")
            ts = datetime(*pub[:6], tzinfo=timezone.utc) if pub else datetime.now(timezone.utc)
            src = e.get("source", {}).get("title", "google_news") if isinstance(e.get("source"), dict) else "google_news"
            items.append({"title": e.get("title", ""), "url": e.get("link", ""), "published": ts, "source": src})
        return items

    def yahoo_rss(self, ticker: str) -> list[dict]:
        import feedparser

        url = f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={quote_plus(ticker)}&region=US&lang=en-US"
        feed = feedparser.parse(url, request_headers=UA)
        items = []
        for e in feed.entries[:40]:
            pub = e.get("published_parsed")
            ts = datetime(*pub[:6], tzinfo=timezone.utc) if pub else datetime.now(timezone.utc)
            items.append({"title": e.get("title", ""), "url": e.get("link", ""), "published": ts, "source": "yahoo"})
        return items

    def gdelt(self, query: str, days: int = 3) -> list[dict]:
        url = "https://api.gdeltproject.org/api/v2/doc/doc"
        params = {"query": f'"{query}"', "mode": "ArtList", "format": "json",
                  "maxrecords": 50, "timespan": f"{days}d", "sort": "DateDesc"}
        r = requests.get(url, params=params, headers=UA, timeout=self.timeout)
        if r.status_code != 200 or not r.text.strip().startswith("{"):
            return []
        items = []
        for a in r.json().get("articles", []):
            try:
                ts = datetime.strptime(a["seendate"], "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
            except Exception:
                ts = datetime.now(timezone.utc)
            if a.get("language", "English") != "English":
                continue
            items.append({"title": a.get("title", ""), "url": a.get("url", ""), "published": ts,
                          "source": a.get("domain", "gdelt")})
        return items

    # ---- orchestration -------------------------------------------------------
    def fetch(self, ticker: str, name: str, market: str, days: int = 3) -> list[dict]:
        query = _clean_query(name)
        items: list[dict] = []
        for src in self.sources:
            try:
                if src == "google_news":
                    items += self.google_news(f'"{query}" stock', market, days)
                elif src == "yahoo_rss" and market in ("US", "NSE", "HK"):
                    items += self.yahoo_rss(ticker)
                elif src == "gdelt":
                    items += self.gdelt(query, days)
            except Exception as e:
                log.debug("news source %s failed for %s: %s", src, ticker, e)
            time.sleep(self.pause_s)
        seen, out = set(), []
        for it in items:
            if not it["url"] or it["url"] in seen or not it["title"]:
                continue
            seen.add(it["url"])
            it.update(ticker=ticker, market=market)
            out.append(it)
        return out


def score_items(items: list[dict], model_kind: str = "auto") -> list[dict]:
    if not items:
        return items
    model = get_sentiment_model(model_kind)
    scores = model.score([i["title"] for i in items])
    for it, s in zip(items, scores):
        it["sentiment"] = float(s)
        it["promo"] = promo_score(it["title"])
        if isinstance(it["published"], datetime):
            it["published"] = it["published"].isoformat()
    return items


# ----------------------------------------------------------------------------
POS_TEMPL = ["{n} beats estimates as profit jumps", "{n} wins large order, shares rise",
             "Analysts upgrade {n} on strong growth outlook", "{n} announces buyback and dividend",
             "{n} reports record revenue, raises guidance"]
NEG_TEMPL = ["{n} misses estimates, shares fall", "{n} faces probe over accounting concerns",
             "Brokerage downgrades {n} on weak demand", "{n} cuts guidance amid margin pressure",
             "{n} shares slump after CEO resignation"]
NEU_TEMPL = ["{n} to hold board meeting next week", "{n} shares trade flat in session",
             "What to watch: {n} ahead of results"]
PROMO_TEMPL = ["{n} MULTIBAGGER alert!! Target 300% upside, buy now before it's too late",
               "Hidden gem {n} set to skyrocket, next 10x stock!", "{n} upper circuit again, operators active, don't miss",
               "Sure-shot tip for tomorrow: {n} to the moon!!"]


def synthetic_news(prices: dict[str, pd.DataFrame], names: dict[str, str], market: str,
                   events: list[dict] | None = None, seed: int = 11, rate: float = 0.25,
                   informativeness: float = 0.6) -> pd.DataFrame:
    """Fake headlines for demos/tests. Sentiment is mildly informative about the
    next few days' returns (like real news), and pump episodes come with spammy
    promotional headlines duplicated across 'sources'."""
    rng = np.random.default_rng(seed)
    model = get_sentiment_model("lexicon")
    rows = []
    for t, df in prices.items():
        if t.startswith("^") or t in ("SPY", "BENCH") or t not in names:
            continue
        r = df["close"].pct_change()
        fwd = r.shift(-1).rolling(3).sum().shift(-2)
        for d, f in fwd.items():
            if rng.random() > rate or pd.isna(f):
                continue
            p_pos = 0.5 + informativeness * np.tanh(f * 25) / 2
            u = rng.random()
            tmpl = POS_TEMPL if u < p_pos * 0.8 else (NEU_TEMPL if u < p_pos * 0.8 + 0.2 else NEG_TEMPL)
            title = rng.choice(tmpl).format(n=names[t])
            ts = (d + pd.Timedelta(hours=int(rng.integers(1, 9)))).tz_localize("UTC")
            rows.append({"url": f"synthetic://{t}/{d.date()}/{len(rows)}", "ticker": t, "market": market,
                         "title": title, "source": rng.choice(["wire", "daily", "times"]),
                         "published": ts.isoformat()})
    for ev in events or []:
        t = ev["ticker"]
        if t not in prices:
            continue
        days = prices[t].loc[ev["start"]:ev["peak"]].index
        for d in days:
            for k in range(int(rng.integers(3, 7))):
                title = rng.choice(PROMO_TEMPL).format(n=names.get(t, t))
                ts = (d + pd.Timedelta(hours=int(rng.integers(0, 12)))).tz_localize("UTC")
                rows.append({"url": f"synthetic://promo/{t}/{d.date()}/{k}/{len(rows)}", "ticker": t,
                             "market": market, "title": title, "source": f"channel{k}",
                             "published": ts.isoformat()})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["sentiment"] = model.score(df["title"].tolist())
    df["promo"] = df["title"].map(promo_score)
    return df
