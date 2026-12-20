"""Alpaca adapter (US stocks).

Paper trading (https://paper-api.alpaca.markets) is the intended use: it fills
against the live US market with fake money, which is the best way to validate
the system before any real money is involved.

Live note for Indian residents: funding a US account goes through the RBI's
Liberalised Remittance Scheme, which does not allow remitting money for margin,
so keep the account long-only and cash-only (the risk manager already enforces it).
Keys go in .env: ALPACA_KEY_ID, ALPACA_SECRET_KEY.
"""
from __future__ import annotations

import logging
import os

import requests

from .base import Broker, OrderResult, Throttle

log = logging.getLogger(__name__)


class AlpacaBroker(Broker):
    name = "alpaca"

    def __init__(self, market: str, live: bool = False, throttle: Throttle | None = None):
        super().__init__(market, throttle)
        self.is_live = live
        self.base = "https://api.alpaca.markets" if live else "https://paper-api.alpaca.markets"
        self.data = "https://data.alpaca.markets"
        key, secret = os.environ.get("ALPACA_KEY_ID"), os.environ.get("ALPACA_SECRET_KEY")
        if not key or not secret:
            raise RuntimeError("ALPACA_KEY_ID / ALPACA_SECRET_KEY missing from .env")
        self.h = {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret}

    def _get(self, url: str, **kw):
        r = requests.get(url, headers=self.h, timeout=20, **kw)
        r.raise_for_status()
        return r.json()

    def cash(self) -> float:
        return float(self._get(f"{self.base}/v2/account")["cash"])

    def positions(self) -> dict[str, float]:
        return {p["symbol"].replace(".", "-"): float(p["qty"]) for p in self._get(f"{self.base}/v2/positions")}

    def avg_prices(self) -> dict[str, float]:
        return {p["symbol"].replace(".", "-"): float(p["avg_entry_price"])
                for p in self._get(f"{self.base}/v2/positions")}

    def quotes(self, tickers):
        out = {}
        syms = ",".join(t.replace("-", ".") for t in tickers)
        try:
            d = self._get(f"{self.data}/v2/stocks/trades/latest", params={"symbols": syms})
            for s, tr in d.get("trades", {}).items():
                out[s.replace(".", "-")] = float(tr["p"])
        except Exception as e:
            log.warning("alpaca quotes failed: %s", e)
        return out

    def place(self, ticker, side, qty, ref_price, client_id) -> OrderResult:
        self.throttle.wait()
        # marketable limit order: never pay more than 0.5% through the reference price
        limit = ref_price * (1.005 if side == "BUY" else 0.995)
        body = {"symbol": ticker.replace("-", "."), "qty": str(qty), "side": side.lower(),
                "type": "limit", "limit_price": f"{limit:.2f}", "time_in_force": "day",
                "client_order_id": client_id[:48]}
        if abs(qty - round(qty)) > 1e-9:
            # fractional quantities: Alpaca accepts these as DAY market orders
            body.update(type="market")
            body.pop("limit_price")
        try:
            r = requests.post(f"{self.base}/v2/orders", headers=self.h, json=body, timeout=20)
            if r.status_code >= 400:
                return OrderResult(False, "rejected", message=r.text[:300])
            d = r.json()
            return OrderResult(True, "submitted", float(d.get("filled_qty") or 0),
                               float(d.get("filled_avg_price") or 0), broker_id=d.get("id"))
        except Exception as e:
            return OrderResult(False, "error", message=str(e))
