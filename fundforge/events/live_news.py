"""Live headlines for EVERY listed company, matched to stock tickers.

India: Economic Times + Moneycontrol RSS feeds, matched to the full NSE company list
       (NSE's public EQUITY_L.csv), so any company, big or small, can be picked up.
US/HK: Google News RSS per followed company.

Every headline is stored (table news_live in the event DB) so the news model gets
more history every day and can be retrained on it.
"""
from __future__ import annotations

import io
import logging
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote_plus

import pandas as pd
import requests

log = logging.getLogger(__name__)
UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36"}
INDIA_FEEDS = [
    "https://economictimes.indiatimes.com/markets/rssfeeds/1977021501.cms",        # markets
    "https://economictimes.indiatimes.com/markets/stocks/rssfeeds/2146842.cms",    # stocks
    "https://economictimes.indiatimes.com/news/company/rssfeeds/2143429.cms",      # company news
    "https://www.moneycontrol.com/rss/business.xml",
    "https://www.moneycontrol.com/rss/marketreports.xml",
    "https://www.moneycontrol.com/rss/buzzingstocks.xml",
]
STOP = {"india", "indian", "bank", "industries", "technologies", "finance", "power", "energy", "international",
        "global", "capital", "services", "systems", "solutions", "infra", "motors", "steel", "pharma", "life",
        "the", "and", "of", "new", "first", "united", "national", "general", "royal", "star", "gold", "silver"}


def _norm(s: str) -> str:
    s = re.sub(r"\b(limited|ltd|pvt|private|corporation|corp|company|co|inc|plc)\b\.?", " ", s, flags=re.I)
    s = s.replace("&", " and ")
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", s.lower()).split())


class NSEMatcher:
    """Finds which NSE-listed companies a headline is about."""

    def __init__(self, cache: Path):
        self.cache = cache
        self.names: list[tuple[str, str]] = []     # (normalized name, symbol)
        self.symbols: set[str] = set()
        self._load()

    def _load(self) -> None:
        df = None
        if self.cache.exists() and (time.time() - self.cache.stat().st_mtime) < 7 * 86400:
            df = pd.read_csv(self.cache)
        else:
            try:
                r = requests.get("https://archives.nseindia.com/content/equities/EQUITY_L.csv", headers=UA, timeout=30)
                if r.status_code == 200 and "SYMBOL" in r.text[:200]:
                    df = pd.read_csv(io.StringIO(r.text))
                    df.to_csv(self.cache, index=False)
            except Exception as e:
                log.warning("NSE company list unavailable: %s", e)
            if df is None and self.cache.exists():
                df = pd.read_csv(self.cache)
        if df is None:
            return
        df.columns = [c.strip().upper() for c in df.columns]
        self.build(list(zip(df["SYMBOL"].astype(str), df["NAME OF COMPANY"].astype(str))))

    def build(self, rows: list[tuple[str, str]]) -> None:
        from collections import Counter

        normed = [(sym, _norm(name).split()) for sym, name in rows]
        first = Counter(w[0] for _, w in normed if w)
        keys: dict[str, str] = {}
        for sym, w in normed:
            if not w:
                continue
            cand = {" ".join(w)}
            if len(w) >= 2:
                cand.add(" ".join(w[:2]))
            if w[0] not in STOP and len(w[0]) >= 5 and first[w[0]] == 1:
                cand.add(w[0])
            for k in cand:
                if len(k) >= 4 and k not in STOP:
                    keys.setdefault(k, f"{sym}.NS")
            self.symbols.add(sym)
        self.names = sorted(keys.items(), key=lambda x: -len(x[0]))

    def match(self, headline: str) -> list[str]:
        h = " " + _norm(headline) + " "
        found: list[str] = []
        for key, t in self.names:
            if f" {key} " in h and t not in found:
                found.append(t)
                h = h.replace(f" {key} ", " ")
            if len(found) >= 3:
                break
        # well-known tickers written in capitals: "BEL", "TCS", "SBI"
        for tok in re.findall(r"\b[A-Z][A-Z&]{2,9}\b", headline):
            if tok in self.symbols and f"{tok}.NS" not in found and len(found) < 3:
                found.append(f"{tok}.NS")
        return found


def fetch_rss(url: str) -> list[dict]:
    import feedparser

    try:
        feed = feedparser.parse(url, request_headers=UA)
    except Exception:
        return []
    out = []
    for e in feed.entries[:80]:
        pub = e.get("published_parsed") or e.get("updated_parsed")
        ts = datetime(*pub[:6], tzinfo=timezone.utc) if pub else datetime.now(timezone.utc)
        out.append({"ts": ts, "title": " ".join(str(e.get("title", "")).split()), "url": e.get("link", ""),
                    "source": url.split("/")[2]})
    return out


def india_headlines(matcher: NSEMatcher) -> list[dict]:
    rows = []
    for u in INDIA_FEEDS:
        for it in fetch_rss(u):
            for t in matcher.match(it["title"]):
                rows.append(dict(it, ticker=t, market="NSE"))
        time.sleep(1)
    return rows


def google_headlines(names: dict[str, str], market: str, hours: int = 6, pause: float = 2.0) -> list[dict]:
    region = {"US": ("en-US", "US", "US:en"), "HK": ("en-HK", "HK", "HK:en"), "NSE": ("en-IN", "IN", "IN:en")}[market]
    rows = []
    for t, name in names.items():
        q = f'"{_norm(name).title()}" when:1d'
        url = f"https://news.google.com/rss/search?q={quote_plus(q)}&hl={region[0]}&gl={region[1]}&ceid={region[2]}"
        for it in fetch_rss(url):
            if (datetime.now(timezone.utc) - it["ts"]).total_seconds() <= hours * 3600:
                rows.append(dict(it, ticker=t, market=market))
        time.sleep(pause)
    return rows
