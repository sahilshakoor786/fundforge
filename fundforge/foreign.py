"""`foreign`: the US pot at Alpaca, run by the bot alone (practice account: real market, pretend money).

It acts as if it only had Sahil's Rs 10,000 after the bank's transfer charges, however big the practice account is.
Rule = the only one that beat stock picking in every test: hold the S&P 500 fund, never leave money idle.
Runs from cron every hour of the US session; buys at most once a day; whatever happens it never spends more than the pot.
Practice only: the address of the real account is not in this file.
"""
from __future__ import annotations

import json
import math
import os
import time
from datetime import datetime, timezone
from pathlib import Path

FUND = "SPY"
RUPEES, BANK_CHARGE = 10_000.0, 1_345.0      # HDFC-type charge: Rs 1,000 + GST, 1.2% on the rate, Rs 45 tax


def pot_cash(budget: float, start_cash: float, cash_now: float) -> float:
    """What is left of the small pot: the budget plus every dollar that came in or went out since the start."""
    return budget + cash_now - start_cash


def order_size(cash: float, px: float, keep: float = 0.01) -> float:
    """Shares (4 decimals) for all the cash but 1%; nothing below $5."""
    spend = cash * (1 - keep)
    return math.floor(spend / px * 1e4) / 1e4 if px > 0 and spend >= 5 else 0.0


def run(broker, state: dict, budget: float, is_open: bool, day: str, order=None, wait=time.sleep) -> tuple[dict, list[str]]:
    say: list[str] = []
    cash = broker.cash()
    if "start_cash" not in state:
        if broker.positions():
            return state, ["PROBLEM: this practice account already holds shares. Reset it at Alpaca, then run again."]
        state.update(start_cash=cash, budget=budget, start_day=day)
    pot = pot_cash(state["budget"], state["start_cash"], cash)
    px = broker.quotes([FUND]).get(FUND, 0.0)
    held = broker.positions().get(FUND, 0.0)
    if is_open and state.get("bought_on") != day:
        q = order_size(pot, px)
        if q > 0:
            r = broker.place(FUND, "BUY", q, px, f"FF-{day}-{FUND}-BUY")       # same id twice on one day is refused by Alpaca
            if r.ok:
                state["bought_on"] = day
                for _ in range(20):
                    new = broker.positions().get(FUND, 0.0)
                    if new > held + 1e-9:
                        break
                    wait(3)
                held = broker.positions().get(FUND, 0.0)
                pot = pot_cash(state["budget"], state["start_cash"], broker.cash())
                say.append(f"BOUGHT {q:g} {FUND} by itself at about ${px:,.2f}")
                state.setdefault("orders", []).append({"day": day, "side": "BUY", "qty": q, "px": px})
            else:
                say.append(f"PROBLEM: order refused: {r.message[:160]}")
    if held and not state.get("px0"):
        state["px0"] = px
    value = pot + held * px
    say.append(f"pot ${value:,.2f} (started ${state['budget']:,.2f}, {value - state['budget']:+,.2f}); {held:g} {FUND}, cash ${pot:,.2f}")
    state.update(value=round(value, 4), seen=datetime.now(timezone.utc).isoformat(timespec="minutes"))
    return state, say


def cmd_foreign(cfg, args) -> None:
    out, f = Path(args.out), Path(cfg.resolve("data/foreign_state.json"))
    head = "=== US pot at Alpaca (practice account, run by the bot alone) ==="
    if not (os.environ.get("ALPACA_KEY_ID") and os.environ.get("ALPACA_SECRET_KEY")):
        out.write_text(head + "\nwaiting for the practice keys: on the server, type  fundforge-keys\n")
        print(out.read_text())
        return
    from zoneinfo import ZoneInfo

    from .execution.alpaca import AlpacaBroker
    b = AlpacaBroker("US", live=False)
    state = json.loads(f.read_text()) if f.exists() else {}
    try:
        clock = b._get(f"{b.base}/v2/clock")
        day = datetime.now(ZoneInfo("America/New_York")).date().isoformat()
        state, say = run(b, state, round((RUPEES - BANK_CHARGE) / args.usd, 2), bool(clock.get("is_open")), day)
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(state, indent=1))
    except Exception as e:
        say = [f"PROBLEM: {type(e).__name__}: {str(e)[:200]}"]
    log = "\n".join(f"{datetime.now(timezone.utc):%d %b %H:%M} UTC  {x}" for x in say)
    old = [x for x in (out.read_text().splitlines()[1:] if out.exists() else []) if "UTC" in x][-60:]
    out.write_text("\n".join([head, *old, log]) + "\n")
    print(log)
