"""OpenAlgo adapter (India — NSE/BSE through 30+ brokers: Zerodha, Upstox, Dhan,
Angel One, Fyers, Kotak, HDFC Sky ...).

OpenAlgo (github.com/marketcalls/openalgo, AGPL, self-hosted) runs next to this
bot on the same server. It handles the broker login, the daily token, and gives
one REST API for every broker. You run OpenAlgo, log in to your broker through
its web UI each morning (Indian brokers require a daily login), and put its API
key in .env as OPENALGO_API_KEY.

Compliance reminders (SEBI retail-algo framework, mandatory since 1 April 2026):
  * orders must come from the static IP registered with your broker, so run this
    on a server with a fixed public IP;
  * stay under 10 orders/second (the Throttle defaults to 8);
  * your broker will ask you to sign an undertaking that you wrote the algo yourself.
Endpoint names follow OpenAlgo's v1 REST API; check docs.openalgo.in if your
version differs. Orders are CNC (delivery), so gains are capital gains, not
speculative intraday income.
"""
from __future__ import annotations

import logging
import os

import requests

from .base import Broker, OrderResult, Throttle

log = logging.getLogger(__name__)


def to_symbol(ticker: str) -> tuple[str, str]:
    if ticker.endswith(".NS"):
        return ticker[:-3], "NSE"
    if ticker.endswith(".BO"):
        return ticker[:-3], "BSE"
    return ticker, "NSE"


class OpenAlgoBroker(Broker):
    name = "openalgo"

    def __init__(self, market: str, live: bool = False, throttle: Throttle | None = None,
                 strategy_name: str = "FundForge"):
        super().__init__(market, throttle)
        self.is_live = live
        self.host = os.environ.get("OPENALGO_HOST", "http://127.0.0.1:5000").rstrip("/")
        self.key = os.environ.get("OPENALGO_API_KEY")
        if not self.key:
            raise RuntimeError("OPENALGO_API_KEY missing from .env")
        self.strategy = strategy_name

    def _post(self, path: str, payload: dict) -> dict:
        r = requests.post(f"{self.host}/api/v1/{path}", json={"apikey": self.key, **payload}, timeout=20)
        r.raise_for_status()
        d = r.json()
        if d.get("status") not in (None, "success"):
            raise RuntimeError(d.get("message", str(d))[:300])
        return d

    def cash(self) -> float:
        d = self._post("funds", {}).get("data", {})
        return float(d.get("availablecash", 0) or 0)

    def positions(self) -> dict[str, float]:
        out: dict[str, float] = {}
        holdings = self._post("holdings", {}).get("data", {})
        for h in holdings.get("holdings", []) if isinstance(holdings, dict) else holdings:
            t = f"{h['symbol']}.NS" if h.get("exchange", "NSE") == "NSE" else f"{h['symbol']}.BO"
            out[t] = out.get(t, 0.0) + float(h.get("quantity", 0))
        for p in self._post("positionbook", {}).get("data", []) or []:
            if p.get("product") == "CNC":
                t = f"{p['symbol']}.NS" if p.get("exchange", "NSE") == "NSE" else f"{p['symbol']}.BO"
                out[t] = out.get(t, 0.0) + float(p.get("quantity", 0))
        return {t: q for t, q in out.items() if q}

    def quotes(self, tickers):
        out = {}
        for t in tickers:
            sym, exch = to_symbol(t)
            try:
                d = self._post("quotes", {"symbol": sym, "exchange": exch}).get("data", {})
                out[t] = float(d.get("ltp"))
            except Exception as e:
                log.debug("openalgo quote %s failed: %s", t, e)
        return out

    def place(self, ticker, side, qty, ref_price, client_id) -> OrderResult:
        self.throttle.wait()
        sym, exch = to_symbol(ticker)
        limit = round(ref_price * (1.005 if side == "BUY" else 0.995), 1)
        payload = {"strategy": self.strategy, "symbol": sym, "exchange": exch, "action": side,
                   "product": "CNC", "pricetype": "LIMIT", "price": str(limit),
                   "quantity": str(int(qty))}
        try:
            d = self._post("placeorder", payload)
            return OrderResult(True, "submitted", broker_id=str(d.get("orderid")))
        except Exception as e:
            return OrderResult(False, "error", message=str(e)[:300])
