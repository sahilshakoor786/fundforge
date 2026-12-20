"""Optional LLM news reviewer — a veto-only analyst.

Why veto-only: in published tests (StockBench, Alpha Arena) LLMs left to trade on
their own mostly failed to beat buy-and-hold and tended to over-trade. They are,
however, good at reading text. So the LLM reads the headlines for each NEW buy
and can block it for concrete red flags. It can never add or enlarge a trade,
and if the API fails the trade simply proceeds on the quantitative signal.
"""
from __future__ import annotations

import json
import logging
import os

import requests

log = logging.getLogger(__name__)

PROMPT = """You are a risk analyst screening a proposed stock purchase for red flags.
Ticker: {ticker} ({name}), market: {market}
Recent headlines (newest first):
{headlines}

Veto ONLY for concrete, serious red flags visible in the headlines: fraud or accounting
allegations, regulator/enforcement action, insolvency or default, trading suspension or
delisting, auditor resignation, promoter share-pledge stress, or signs the stock is being
promoted/pumped. Ordinary bad news (a weak quarter, a downgrade) is NOT a veto.
Reply with JSON only: {{"veto": true|false, "reason": "<one sentence>", "red_flags": ["..."]}}"""


class LLMReviewer:
    def __init__(self, model: str = "claude-haiku-5-5", max_calls_per_day: int = 60, store=None):
        self.model = model
        self.key = os.environ.get("ANTHROPIC_API_KEY")
        self.max_calls = max_calls_per_day
        self.store = store

    @property
    def available(self) -> bool:
        return bool(self.key)

    def _calls_today(self, day: str) -> int:
        return int(self.store.kv_get(f"llm_calls:{day}", 0)) if self.store else 0

    def review(self, ticker: str, name: str, market: str, headlines: list[str], day: str) -> dict:
        if not self.available or not headlines:
            return {"veto": False, "reason": "no review (no key or no headlines)", "red_flags": []}
        cache_key = f"llm_review:{day}:{ticker}"
        if self.store and (cached := self.store.kv_get(cache_key)):
            return cached
        if self._calls_today(day) >= self.max_calls:
            return {"veto": False, "reason": "daily LLM budget used", "red_flags": []}
        text = PROMPT.format(ticker=ticker, name=name, market=market,
                             headlines="\n".join(f"- {h}" for h in headlines[:25]))
        try:
            r = requests.post(
                "https://api.anthropic.com/v1/messages",
                headers={"x-api-key": self.key, "anthropic-version": "2023-06-01",
                         "content-type": "application/json"},
                json={"model": self.model, "max_tokens": 300,
                      "messages": [{"role": "user", "content": text}]},
                timeout=40,
            )
            r.raise_for_status()
            content = "".join(b.get("text", "") for b in r.json().get("content", []))
            start, end = content.find("{"), content.rfind("}")
            res = json.loads(content[start:end + 1])
            res = {"veto": bool(res.get("veto")), "reason": str(res.get("reason", ""))[:300],
                   "red_flags": list(res.get("red_flags", []))[:5]}
        except Exception as e:
            log.warning("LLM review failed for %s: %s", ticker, e)
            res = {"veto": False, "reason": f"review error: {e.__class__.__name__}", "red_flags": []}
        if self.store:
            self.store.kv_set(cache_key, res)
            self.store.kv_set(f"llm_calls:{day}", self._calls_today(day) + 1)
        return res
