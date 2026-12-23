#!/usr/bin/env python3
"""The US pot at Alpaca. One small file, used for practice AND for real money, so practice proves the same code.

    python3 us_pot.py practice      practice account (key starts with PK)
    python3 us_pot.py real          real account; only runs after Sahil typed `fundforge-real on` on the server

What it may do: BUY one fund (SPY, the S&P 500) with cash, once a day at most, never above the dollar limit he typed.
What it can't do: sell, borrow, buy anything else, move money. Everything it knows comes from Alpaca's own order list,
so a lost file can't make it buy twice. In real mode any problem switches it off until he switches it on again.
Uses only what comes with Python, so the real copy needs nothing else and never changes by itself.
"""
import json
import math
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

FUND, LEAST, KEEP, CLEAN_DAYS = "SPY", 5.0, 0.005, 5
PRACTICE_LIMIT = 93.23                       # Rs 10,000 minus about Rs 1,345 of bank charges, at 92.83 a dollar
WAITING = {"new", "accepted", "pending_new", "partially_filled", "accepted_for_bidding", "held", "pending_replace",
           "pending_cancel", "calculated", "stopped"}
BAD = {"rejected", "suspended", "canceled", "expired"}
BASE = {"practice": "https://paper-api.alpaca.markets", "real": "https://api.alpaca.markets"}
DATA = "https://data.alpaca.markets"


class Api:
    def __init__(self, mode, key, secret):
        if (mode == "practice") != key.startswith("PK"):
            raise RuntimeError(f"these keys do not belong to a {mode} account")
        self.base, self.h = BASE[mode], {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret, "Content-Type": "application/json"}

    def _call(self, url, body=None):
        req = urllib.request.Request(url, headers=self.h, data=None if body is None else json.dumps(body).encode())
        try:
            with urllib.request.urlopen(req, timeout=25) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"Alpaca said {e.code}: {e.read().decode(errors='replace')[:160]}") from None

    def account(self): return self._call(self.base + "/v2/account")
    def clock(self): return self._call(self.base + "/v2/clock")
    def orders(self): return self._call(self.base + "/v2/orders?" + urllib.parse.urlencode({"status": "all", "limit": 500, "symbols": FUND}))
    def price(self): return self._call(f"{DATA}/v2/stocks/trades/latest?symbols={FUND}")["trades"][FUND]
    def buy(self, dollars, cid):
        return self._call(self.base + "/v2/orders", {"symbol": FUND, "notional": f"{dollars:.2f}", "side": "buy", "type": "market",
                                                     "time_in_force": "day", "client_order_id": cid})


def ours(orders, tag):
    mine = [o for o in orders if str(o.get("client_order_id", "")).startswith(tag)]
    qty = sum(float(o.get("filled_qty") or 0) for o in mine)
    spent = sum(float(o.get("filled_qty") or 0) * float(o.get("filled_avg_price") or 0) for o in mine)
    return mine, qty, spent


def room(limit, spent, acct):
    """Dollars it may still use: the limit less what it spent, and never more than the settled cash (no borrowing)."""
    cash = min(float(acct["cash"]), float(acct.get("non_marginable_buying_power") or acct["cash"]))
    return max(0.0, min(limit - spent, cash))


def look(api, limit, mode, wait=time.sleep):
    """One look. Returns (lines, problem or None, facts)."""
    tag, say = {"practice": "FFP-", "real": "FFR-"}[mode], []
    acct, clock = api.account(), api.clock()
    if acct.get("status") != "ACTIVE" or acct.get("trading_blocked") or acct.get("account_blocked"):
        return say, "the account is not open for trading", {}
    day = clock["timestamp"][:10]                                       # New York date
    mine, qty, spent = ours(api.orders(), tag)
    if spent > limit * 1.01:
        return say, f"it has spent ${spent:,.2f}, more than the limit ${limit:,.2f}", {}
    today = [o for o in mine if o["client_order_id"] == tag + day]
    if today and today[0]["status"] in BAD and not float(today[0].get("filled_qty") or 0):
        return say, f"today's order was {today[0]['status']}", {}
    tick = api.price()
    px = float(tick["p"])
    free = room(limit, spent, acct)
    if clock["is_open"] and not today and not any(o["status"] in WAITING for o in mine) and free >= LEAST:
        now = datetime.fromisoformat(clock["timestamp"][:19] + clock["timestamp"][-6:])
        seen = datetime.fromisoformat(tick["t"][:19] + "+00:00")
        if abs((now - seen).total_seconds()) > 1200:
            say.append("price is old: no order this time")
        else:
            dollars = math.floor(free * (1 - KEEP) * 100) / 100
            api.buy(dollars, tag + day)
            for _ in range(20):
                wait(3)
                mine, qty, spent = ours(api.orders(), tag)
                o = next((x for x in mine if x["client_order_id"] == tag + day), {})
                if o.get("status") == "filled":
                    say.append(f"BOUGHT ${dollars:,.2f} of {FUND} at ${float(o['filled_avg_price']):,.2f}")
                    break
                if o.get("status") in BAD:
                    return say, f"order {o['status']}", {}
            else:
                say.append(f"order for ${dollars:,.2f} sent, waiting for it to fill")
    value = qty * px
    say.append(f"{qty:.4f} {FUND} worth ${value:,.2f}, paid ${spent:,.2f}, profit {value - spent:+,.2f}; limit ${limit:,.2f}")
    return say, None, {"day": day, "open": bool(clock["is_open"]), "qty": qty}


def keys(path):
    d = dict(x.split("=", 1) for x in Path(path).read_text().split() if "=" in x)
    return d["ALPACA_KEY_ID"], d["ALPACA_SECRET_KEY"]


def note(path, lines, head):
    stamp = f"{datetime.now(timezone.utc):%d %b %H:%M} UTC  "
    old = [x for x in (path.read_text().splitlines()[1:] if path.exists() else []) if "UTC" in x][-80:]
    path.write_text("\n".join([head, *old, *(stamp + x for x in lines)]) + "\n")
    print("\n".join(lines))


def main(mode, etc=Path("/etc/fundforge"), home=None, out=None, api=None, wait=time.sleep):
    home = Path(home or {"practice": "data", "real": "/var/lib/fundforge-real"}[mode])
    out = Path(out or {"practice": "reports/foreign.txt", "real": home / "log.txt"}[mode])
    head = f"=== US pot at Alpaca ({'practice account, pretend money' if mode == 'practice' else 'REAL MONEY'}) ==="
    f, kf, off = home / "us_pot.json", Path(etc) / {"practice": "alpaca.env", "real": "real.env"}[mode], home / "OFF"
    home.mkdir(parents=True, exist_ok=True)
    if mode == "real" and off.exists():
        return print("real money is OFF:", off.read_text().strip())
    if api is None and not kf.exists():
        out.write_text(head + "\nwaiting for the keys\n")
        return print("waiting for the keys")
    state = json.loads(f.read_text()) if f.exists() else {"clean": [], "problems": []}
    try:
        api = api or Api(mode, *keys(kf))
        limit = PRACTICE_LIMIT if mode == "practice" else float((home / "limit").read_text())
        say, bad, facts = look(api, limit, mode, wait)
    except (urllib.error.URLError, TimeoutError, ConnectionError) as e:                  # line down: try again next hour, nothing else
        return note(out, [f"no connection ({type(e).__name__}), trying again next hour"], head)
    except Exception as e:
        say, bad, facts = [], f"{type(e).__name__}: {str(e)[:200]}", {}
    if bad:
        say.append("PROBLEM: " + bad)
        state["problems"].append(f"{datetime.now(timezone.utc):%Y-%m-%d %H:%M} {bad}")
        state["clean"] = []                                             # the count of clean days starts again
        if mode == "real":
            off.write_text(bad + "\n")
            say.append("Switched OFF. Nothing more is bought until you type  fundforge-real on")
    elif facts["open"] and facts["qty"] > 0 and facts["day"] not in state["clean"]:
        state["clean"].append(facts["day"])
    f.write_text(json.dumps(state, indent=1))
    if mode == "practice":
        say.append(f"clean practice days: {len(state['clean'])} of {CLEAN_DAYS}")
    note(out, say, head)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] in BASE else "practice")
