"""News sentiment and hype/promotion detection.

FinBertSentiment  - ProsusAI/finbert (finance-tuned BERT); best quality, needs
                    `pip install transformers torch` (your RTX 3060 runs it easily,
                    a small CPU server handles a few thousand headlines a day).
LexiconSentiment  - dependency-free fallback using a finance word list.
promo_score       - detects pump-style promotional language ("multibagger",
                    "rocket", "target 500%", "buy before it's too late"...).
"""
from __future__ import annotations

import logging
import math
import re
from functools import lru_cache

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

POS = {
    "beat", "beats", "surge", "surges", "soar", "soars", "jump", "jumps", "rally", "rallies", "record",
    "profit", "profits", "growth", "grows", "upgrade", "upgraded", "outperform", "strong", "robust",
    "gain", "gains", "rise", "rises", "higher", "expands", "expansion", "wins", "win", "contract",
    "order", "orders", "approval", "approved", "dividend", "buyback", "raises", "exceeds", "bullish",
    "optimistic", "momentum", "boost", "boosts", "launch", "partnership", "acquire", "acquires",
    "breakthrough", "upbeat", "accelerate", "accelerates", "recovery", "rebound", "inflow", "inflows",
}
NEG = {
    "miss", "misses", "plunge", "plunges", "fall", "falls", "drop", "drops", "slump", "slumps", "loss",
    "losses", "decline", "declines", "downgrade", "downgraded", "underperform", "weak", "weaker", "cut",
    "cuts", "lower", "probe", "investigation", "fraud", "lawsuit", "sued", "penalty", "fine", "fined",
    "ban", "banned", "raid", "default", "defaults", "bankruptcy", "insolvency", "resigns", "resignation",
    "recall", "warning", "warns", "bearish", "concern", "concerns", "pressure", "sell-off", "selloff",
    "crash", "crashes", "tumble", "tumbles", "outflow", "outflows", "delay", "delays", "scam", "halt",
    "suspended", "suspension", "sebi", "sec", "pledge", "downbeat", "layoffs", "strike",
}
NEGATORS = {"not", "no", "never", "without", "fails", "failed", "unlikely"}
PROMO = [
    r"multi[- ]?bagger", r"\brocket\b", r"to the moon", r"\b\d{2,4}\s?%\s?(upside|returns?|gain)",
    r"\btarget\s*(price)?\s*\d", r"buy (now|before)", r"don'?t miss", r"next (big|\w+ ?bagger)",
    r"jackpot", r"guaranteed", r"sure[- ]shot", r"upper circuit", r"hidden gem", r"penny stock",
    r"\b10x\b|\b100x\b", r"explode", r"skyrocket", r"insane (gains|returns)", r"get rich",
    r"operator", r"tip(s)? for tomorrow", r"breakout alert",
]
_PROMO_RE = re.compile("|".join(PROMO), re.I)
_WORD_RE = re.compile(r"[a-zA-Z][a-zA-Z\-']+")


def promo_score(text: str) -> float:
    """0..1 — how much a headline reads like a stock promotion."""
    hits = len(_PROMO_RE.findall(text or ""))
    exclaim = min((text or "").count("!"), 3)
    caps = sum(1 for w in (text or "").split() if len(w) > 3 and w.isupper())
    raw = hits * 0.6 + exclaim * 0.15 + min(caps, 3) * 0.1
    return float(min(1.0, raw))


class LexiconSentiment:
    name = "lexicon"

    def score(self, texts: list[str]) -> list[float]:
        out = []
        for t in texts:
            words = [w.lower() for w in _WORD_RE.findall(t or "")]
            s, n = 0.0, 0
            for i, w in enumerate(words):
                v = 1.0 if w in POS else (-1.0 if w in NEG else 0.0)
                if v:
                    if any(x in NEGATORS for x in words[max(0, i - 3):i]):
                        v = -v
                    s += v
                    n += 1
            out.append(0.0 if n == 0 else math.tanh(s / math.sqrt(n + 1)))
        return out


class FinBertSentiment:
    name = "finbert"

    def __init__(self, model: str = "ProsusAI/finbert"):
        from transformers import pipeline  # heavy import

        self.pipe = pipeline("text-classification", model=model, top_k=None, truncation=True)

    def score(self, texts: list[str]) -> list[float]:
        if not texts:
            return []
        res = self.pipe(list(texts), batch_size=32)
        out = []
        for r in res:
            p = {d["label"].lower(): d["score"] for d in r}
            out.append(float(p.get("positive", 0) - p.get("negative", 0)))
        return out


@lru_cache(maxsize=2)
def get_sentiment_model(kind: str = "auto"):
    if kind in ("auto", "finbert"):
        try:
            m = FinBertSentiment()
            log.info("Using FinBERT sentiment model")
            return m
        except Exception as e:
            if kind == "finbert":
                log.warning("FinBERT unavailable (%s); falling back to lexicon", e)
    return LexiconSentiment()


def _title_key(title: str) -> str:
    words = sorted(set(w.lower() for w in _WORD_RE.findall(title or "") if len(w) > 3))
    return " ".join(words[:8])


def daily_news_features(news: pd.DataFrame, dates: pd.DatetimeIndex, tickers: list[str],
                        half_life_days: float = 2.0, window_days: int = 7) -> dict[str, pd.DataFrame]:
    """Aggregate scored headlines into per-day, per-ticker features (no look-ahead:
    a headline published on day d only affects features for day d and later).

    Returns dict of DataFrames (date x ticker): sentiment, news_count, promo, dup_ratio.
    """
    empty = pd.DataFrame(0.0, index=dates, columns=tickers)
    if news is None or news.empty:
        return {"sentiment": empty.copy(), "news_count": empty.copy(),
                "promo": empty.copy(), "dup_ratio": empty.copy()}
    df = news.copy()
    df["day"] = pd.to_datetime(df["published"], utc=True).dt.tz_localize(None).dt.normalize()
    df["key"] = df["title"].map(_title_key)
    g = df.groupby(["day", "ticker"])
    daily = pd.DataFrame({
        "s_sum": g["sentiment"].sum(), "n": g.size(), "promo": g["promo"].mean(),
        "uniq": g["key"].nunique(),
    }).reset_index()
    out = {}
    lam = math.log(2) / max(half_life_days, 1e-6)
    for field in ("s_sum", "n", "promo", "uniq"):
        wide = daily.pivot(index="day", columns="ticker", values=field)
        wide = wide.reindex(columns=tickers).reindex(dates.union(wide.index)).fillna(0.0)
        if field in ("s_sum", "n"):
            # exponentially decayed sum over a trailing window
            dec = wide.ewm(alpha=1 - math.exp(-lam), adjust=False).mean() * (1 / (1 - math.exp(-lam)))
            wide = dec
        else:
            wide = wide.rolling(window_days, min_periods=1).mean()
        out[field] = wide.reindex(dates)
    n = out["n"].clip(lower=0)
    sentiment = (out["s_sum"] / (n + 1.0)).clip(-1, 1)
    raw_n = daily.pivot(index="day", columns="ticker", values="n").reindex(columns=tickers)
    raw_n = raw_n.reindex(dates.union(raw_n.index)).fillna(0).rolling(window_days, min_periods=1).sum().reindex(dates)
    uniq = daily.pivot(index="day", columns="ticker", values="uniq").reindex(columns=tickers)
    uniq = uniq.reindex(dates.union(uniq.index)).fillna(0).rolling(window_days, min_periods=1).sum().reindex(dates)
    dup = (1 - uniq / raw_n.replace(0, np.nan)).fillna(0).clip(0, 1)
    return {"sentiment": sentiment.fillna(0.0), "news_count": raw_n.fillna(0.0),
            "promo": out["promo"].fillna(0.0), "dup_ratio": dup}
