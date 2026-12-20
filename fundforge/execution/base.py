"""Broker interface + order-rate throttle shared by all execution adapters."""
from __future__ import annotations

import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class OrderResult:
    ok: bool
    status: str            # filled | submitted | rejected | error
    filled_qty: float = 0.0
    avg_price: float = 0.0
    broker_id: str | None = None
    message: str = ""


class Throttle:
    """Token bucket. NSE treats >10 orders/sec from a self-coded algo as needing
    exchange registration, so the default is 8/sec with headroom."""

    def __init__(self, per_second: float = 8.0):
        self.rate = max(per_second, 0.1)
        self.tokens = self.rate
        self.last = time.monotonic()
        self.lock = threading.Lock()

    def wait(self) -> None:
        with self.lock:
            while True:
                now = time.monotonic()
                self.tokens = min(self.rate, self.tokens + (now - self.last) * self.rate)
                self.last = now
                if self.tokens >= 1:
                    self.tokens -= 1
                    return
                time.sleep((1 - self.tokens) / self.rate)


class Broker(ABC):
    name = "base"
    is_live = False

    def __init__(self, market: str, throttle: Throttle | None = None):
        self.market = market
        self.throttle = throttle or Throttle()

    @abstractmethod
    def cash(self) -> float: ...

    @abstractmethod
    def positions(self) -> dict[str, float]:
        """ticker -> quantity"""

    @abstractmethod
    def place(self, ticker: str, side: str, qty: float, ref_price: float, client_id: str) -> OrderResult: ...

    def quotes(self, tickers: list[str]) -> dict[str, float]:
        """Live quotes if the broker offers them; empty dict means 'use data provider'."""
        return {}

    def avg_prices(self) -> dict[str, float]:
        return {}

    def equity(self, prices: dict[str, float]) -> float:
        return self.cash() + sum(q * prices.get(t, 0.0) for t, q in self.positions().items())
