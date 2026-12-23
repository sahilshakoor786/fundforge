"""Real money: the bot plans, checks and records. Sahil moves the money and presses every button himself.

What this file can never do: send a payment, log in anywhere, or place a real order. In live mode the broker
connection is wrapped in `AskFirst`, which turns each order into a slip and refuses to send it.

Money stays in two places, both in his own name:
  1. his broker account  - only the price of the next slip, moved there the same morning
  2. his own bank account - Rs 15,000 for IPO applications; UPI only blocks it, nothing leaves unless he is drawn
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import datetime, time as dtime, timedelta
from pathlib import Path

from .execution.base import Broker, OrderResult

# Published charges, checked 22 Dec 2026 (GST included where charged). Always confirm on the broker's own page.
#            per buy/sell order           flat fee per fund sold   yearly account fee
BROKERS = {"Zerodha": (lambda v: 0.0, 15.34, 354.0),
           "Dhan": (lambda v: 0.0, 14.75, 0.0),
           "Groww": (lambda v: 1.18 * min(20, max(5, 0.001 * v)), 23.60, 0.0),
           "Angel One": (lambda v: 1.18 * min(20, max(5, 0.001 * v)), 23.60, 283.2),
           "Upstox": (lambda v: 23.60, 23.60, 354.0)}


@dataclass
class Limits:
    """A slip that breaks any of these is not shown as OK. Changing them is Sahil's decision."""
    allowed: tuple = ("NIFTYBEES.NS", "JUNIORBEES.NS", "GOLDBEES.NS")
    max_total: float = 10_000.0          # all real money in funds, at cost
    max_order: float = 4_000.0
    max_orders_day: int = 3
    max_gap: float = 0.006               # limit price may be at most this far from the live price
    open_at: dtime = dtime(9, 30)        # not in the jumpy first minutes, not at the very end
    close_at: dtime = dtime(15, 10)
    valid_min: int = 30
    stop: bool = False


@dataclass
class Slip:
    fund: str
    side: str
    units: int
    limit: float
    live: float
    made: datetime
    why: str = ""
    problems: list = field(default_factory=list)

    @property
    def money(self) -> float:
        return round(self.units * self.limit, 2)


def check(s: Slip, lim: Limits, now: datetime, in_funds: float = 0.0, orders_today: int = 0, held: float = 0.0) -> list[str]:
    """Every reason not to place this order. Empty list = fine to show."""
    p = []
    if lim.stop:
        p.append("the stop switch is on")
    if "JSW" in s.fund.upper():
        p.append("JSW group: never")
    if s.fund not in lim.allowed:
        p.append("not one of the approved funds")
    if s.side not in ("BUY", "SELL"):
        p.append("only plain buy or sell")
    if s.units <= 0 or s.units != int(s.units):
        p.append("units must be whole and above zero")
    if s.side == "SELL" and s.units > held:
        p.append("selling more than you own")
    if s.live <= 0 or abs(s.limit / max(s.live, 1e-9) - 1) > lim.max_gap:
        p.append("limit price too far from the live price")
    if s.money > lim.max_order:
        p.append(f"above Rs {lim.max_order:,.0f} for one order")
    if s.side == "BUY" and in_funds + s.money > lim.max_total:
        p.append(f"above Rs {lim.max_total:,.0f} of real money in total")
    if orders_today >= lim.max_orders_day:
        p.append(f"already {lim.max_orders_day} orders today")
    if now - s.made > timedelta(minutes=lim.valid_min):
        p.append(f"older than {lim.valid_min} minutes: ask for a new one")
    if now.weekday() >= 5 or not lim.open_at <= now.time() <= lim.close_at:
        p.append("place it between 9:30 am and 3:10 pm on a trading day")
    return p


def buy_plan(budget: float, live: dict[str, float], funds: dict[str, float], held: dict[str, float] | None = None,
             now: datetime | None = None, gap: float = 0.003) -> list[Slip]:
    """Whole units of each fund for this budget, never above it even at the limit price."""
    from .strategy.portfolio import sweep_orders
    held = held or {}
    now = now or datetime.now()
    lim = {t: math.ceil(live[t] * (1 + gap) * 100) / 100 for t in funds}
    total = budget + sum(held.get(t, 0) * lim[t] for t in funds)
    o = sweep_orders(funds, total, budget, lim, held, 1, False, 0.40, 0.0, 0.0)
    return [Slip(x.ticker, "BUY", int(x.qty), lim[x.ticker], live[x.ticker], now, "fund mix") for x in o]


SEND_BACK = 100          # the first withdrawal, to prove that money comes out again


def transfer_needed(slips: list[Slip], at_broker: float = 0.0, broker: str | None = None) -> int:
    """Rupees to send to the broker: the slips at their limit price + charges + a little spare, rounded up to 50."""
    buys = [s for s in slips if s.side == "BUY"]
    fee = sum(BROKERS[broker][0](s.money) for s in buys) if broker else 0.0
    need = sum(s.money for s in buys) * 1.0005 + fee + (10 if buys else 0) - at_broker
    return int(max(0, math.ceil(need / 50) * 50))


def sip_split(amount: float, live: dict[str, float]) -> tuple[dict[str, int], float]:
    """What a broker's automatic monthly plan (amount split equally, whole units, rounded down) buys, and the rest."""
    part = amount / len(live)
    units = {t: int(part // px) for t, px in live.items()}
    return units, amount - sum(units[t] * live[t] for t in live)


def sip_least(live: dict[str, float], spare: float = 1.05) -> int:
    """Smallest equal-split amount that buys at least one unit of every fund, rounded up to Rs 100."""
    return int(math.ceil(max(live.values()) * len(live) * spare / 100) * 100)


def yearly_cost(broker: str, budget: float, buys: int = 3, later_buys: int = 1, sells: int = 1) -> tuple[float, float]:
    """(first year, later years) charges for the fund plan at this broker, account fee free in year one."""
    per, dp, amc = BROKERS[broker]
    one = budget / 3
    year = later_buys * per(one * 0.3) + sells * (per(one * 0.3) + dp)
    return buys * per(one) + year, year + amc


class AskFirst(Broker):
    """Wraps a real broker connection: may read cash and holdings, never sends an order."""
    is_live = True

    def __init__(self, inner: Broker, folder: str | Path = "data/real", notify=None, limits: Limits | None = None):
        super().__init__(inner.market, inner.throttle)
        self.name, self.inner, self.notify, self.limits = f"ask-first:{inner.name}", inner, notify, limits or Limits()
        self.file = Path(folder) / "slips.json"

    def cash(self) -> float:
        return self.inner.cash()

    def positions(self) -> dict[str, float]:
        return self.inner.positions()

    def quotes(self, tickers):
        return self.inner.quotes(tickers)

    def place(self, ticker, side, qty, ref_price, client_id) -> OrderResult:
        now = datetime.now()
        s = Slip(ticker, side, int(qty), round(ref_price * (1.003 if side == "BUY" else 0.997), 2), ref_price, now, client_id)
        s.problems = check(s, self.limits, now, held=self.positions().get(ticker, 0.0))
        self.file.parent.mkdir(parents=True, exist_ok=True)
        old = json.loads(self.file.read_text()) if self.file.exists() else []
        old.append({"fund": ticker, "side": side, "units": s.units, "limit": s.limit, "made": now.isoformat(), "problems": s.problems})
        self.file.write_text(json.dumps(old[-50:], indent=1))
        if self.notify:
            self.notify(f"REAL ORDER SLIP, waiting for you: {side} {s.units} {ticker} at limit {s.limit:,.2f} = Rs {s.money:,.0f}"
                        + (f" - DO NOT PLACE: {'; '.join(s.problems)}" if s.problems else ""))
        return OrderResult(False, "waiting for you", message="slip written; real orders are only placed by Sahil")


def cmd_real_plan(cfg, args) -> None:
    from zoneinfo import ZoneInfo

    from .pipeline import FUND_NAMES, funds_of, make_provider
    now = datetime.now(ZoneInfo("Asia/Kolkata")).replace(tzinfo=None)
    funds, lim, budget = funds_of(cfg, "NSE"), Limits(), float(args.budget)
    live = make_provider(cfg).latest_prices(sorted(funds))
    L = [f"=== REAL MONEY PLAN (India) {now:%d %b %Y %H:%M} ===", "Prices are the latest seen. The real slip is made fresh on the day.", ""]
    if set(live) < set(funds):
        L.append("prices missing: no plan")
    else:
        test = [Slip(t, "BUY", 1, math.ceil(live[t] * 100.3) / 100, live[t], now, "test") for t in funds]
        full = buy_plan(budget - sum(live[t] for t in funds), live, funds, {t: 1 for t in funds}, now)
        first = transfer_needed(test) + SEND_BACK                       # enough to also try a withdrawal
        left = first - SEND_BACK - sum(s.money for s in test) * 1.0005    # still at the broker after that
        for name, sl, have, send in ((f"STEP 1, small test: one unit of each, then Rs {SEND_BACK} back to the bank", test, 0.0, first),
                                     (f"STEP 2, the rest of Rs {budget:,.0f}", full, sum(live.values()), transfer_needed(full, left))):
            L.append(f"{name}: send Rs {send:,}")
            for s in sl:
                bad = [p for p in check(s, lim, now.replace(hour=11, minute=0) if now.weekday() < 5 else s.made, have) if "older" not in p]
                L.append(f"   BUY {s.units:>3} {s.fund[:-3]:<11} ({FUND_NAMES.get(s.fund, '')}) limit {s.limit:>8,.2f} = Rs {s.money:>8,.2f}"
                         + (f"   PROBLEM: {'; '.join(bad)}" if bad else ""))
                have += s.money if s.side == "BUY" else 0
            L.append("")
        L.append("AUTOMATIC: the broker's own monthly plan (Zerodha Kite: Orders > SIP), split equally, paid by UPI autopay")
        for amt in sorted({max(sip_least(live), 2500), 5000, 7500, 10000}):
            u, rest = sip_split(amt, live)
            L.append(f"   Rs {amt:>6,}: " + ", ".join(f"{n} {t[:-3]}" for t, n in u.items()) + f", Rs {rest:,.0f} left in the account")
        L.append("")
    L += [f"CHARGES for this plan on Rs {budget:,.0f} (3 buys, then about 1 sale and 1 buy a year)",
          f"   {'broker':<10} {'first year':>11} {'later years':>12} {'if you own a 2nd demat account':>32}"]
    for b in BROKERS:
        a, z = yearly_cost(b, budget)
        L.append(f"   {b:<10} Rs {a:>8,.0f} Rs {z - BROKERS[b][2]:>9,.0f} Rs {z:>29,.0f}")
    L += ["   (With only one demat account and under Rs 4 lakh in it, it counts as a 'basic' account: no yearly fee.)", "",
          "HARD LIMITS: only the 3 funds; Rs 10,000 in total; Rs 4,000 an order; 3 orders a day; limit orders only; slips die after 30 minutes."]
    txt = "\n".join(L) + "\n"
    Path(args.out).write_text(txt)
    print(txt)
