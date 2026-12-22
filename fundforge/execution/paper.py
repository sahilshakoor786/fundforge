"""Paper broker: simulated fills at the reference price plus slippage and costs.

State (cash + positions) lives in the SQLite journal, so paper trading survives
restarts exactly like a real account would.
"""
from __future__ import annotations

from ..fees import fee_terms, filled, order_fee
from ..storage import Store
from .base import Broker, OrderResult, Throttle


class PaperBroker(Broker):
    name = "paper"
    is_live = False

    def __init__(self, market: str, store: Store, starting_cash: float,
                 cost_bps_per_side: float = 10.0, slippage_bps: float = 5.0,
                 throttle: Throttle | None = None, flat_fee_per_sell: float = 0.0,
                 terms: dict | None = None, today=None, tz=None):
        super().__init__(market, throttle)
        self.store = store
        self.cost = cost_bps_per_side / 1e4
        self.slip = slippage_bps / 1e4
        self.flat_fee = float(flat_fee_per_sell or 0)
        self.terms, self.today, self.tz = terms, today, tz       # dated fee rules (fees.py), if the market has them
        if store.get_cash(market) is None:
            store.set_cash(market, float(starting_cash))

    def cash(self) -> float:
        return float(self.store.get_cash(self.market) or 0.0)

    def positions(self) -> dict[str, float]:
        return {t: q for t, (q, _) in self.store.get_positions(self.market).items()}

    def avg_prices(self) -> dict[str, float]:
        return {t: p for t, (_, p) in self.store.get_positions(self.market).items()}

    def fee(self, ticker: str, side: str, qty: float, px: float) -> float:
        if not self.terms or self.today is None:
            return order_fee(side, qty, px, self.cost, self.flat_fee)
        day = self.today()
        k = fee_terms(self.terms, day)
        got = 0.0
        if side == "SELL" and k["flat"] and k["same_day"]:
            got = sum(q for d, t, s, q, _ in filled(self.store, self.market, self.tz) if d == day and t == ticker and s == "BUY")
        return order_fee(side, qty, px, k["cost"], k["flat"], k["min_fee"], got)

    def place(self, ticker, side, qty, ref_price, client_id) -> OrderResult:
        self.throttle.wait()
        if qty <= 0 or ref_price <= 0:
            return OrderResult(False, "rejected", message="bad qty/price")
        pos = self.store.get_positions(self.market)
        cur_q, cur_p = pos.get(ticker, (0.0, 0.0))
        cash = self.cash()
        if side == "BUY":
            px = ref_price * (1 + self.slip)
            total = qty * px + self.fee(ticker, side, qty, px)
            if total > cash + 1e-6:
                return OrderResult(False, "rejected", message="insufficient paper cash")
            new_q = cur_q + qty
            new_p = (cur_q * cur_p + qty * px) / new_q
            self.store.set_cash(self.market, cash - total)
            self.store.set_position(self.market, ticker, new_q, new_p)
        else:
            if qty > cur_q + 1e-9:
                return OrderResult(False, "rejected", message="paper broker does not short")
            px = ref_price * (1 - self.slip)
            self.store.set_cash(self.market, cash + qty * px - self.fee(ticker, side, qty, px))
            self.store.set_position(self.market, ticker, cur_q - qty, cur_p)
        return OrderResult(True, "filled", qty, px, broker_id=f"paper-{client_id}")
