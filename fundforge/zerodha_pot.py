#!/usr/bin/env python3
"""The India pot at Zerodha. One small file, uses only what comes with Python.

    python3 zerodha_pot.py check             no account, no orders: shows live prices and what it would buy
    python3 zerodha_pot.py login practice    log in to Zerodha's own practice server (sandbox), then one look there
    python3 zerodha_pot.py login real        Sahil logs in; the bot may then buy until 6 the next morning
    python3 zerodha_pot.py real              one look (cron); does nothing without that day's login

Real mode only exists after Sahil typed `fundforge-zerodha on`, which asks whether Zerodha has said yes in writing.
What it may do: BUY three funds (NIFTY 50, NIFTY Next 50, gold) in equal parts with cash, limit orders only, one round a
day, never above the rupee limit he typed. The first round is one unit of each. New money goes to whatever is lowest.
What it can't do: sell, borrow, buy anything else, move money. Any refused order switches it off.
"""
import hashlib
import json
import math
import os
import re
import socket
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

FUNDS = ("NIFTYBEES", "JUNIORBEES", "GOLDBEES")
GAP, MOST, SPARE, CLEAN_DAYS = 0.003, 0.40, 15.0, 3      # limit price 0.3% above; one fund at most 40%; Rs 15 left for charges
IST = timezone(timedelta(hours=5, minutes=30))
API = {"real": "https://api.kite.trade", "practice": "https://sandbox.kite.trade/oms"}
LOGIN = {"real": "https://kite.zerodha.com/connect/login?v=3&api_key=", "practice": "https://sandbox.kite.trade/connect/login?api_key="}
DEMO = {"KITE_KEY": "sandboxdemo", "KITE_SECRET": "sandboxdemo-secret", "KITE_USER": ""}      # printed in Zerodha's own guide

_all = socket.getaddrinfo                                # Zerodha checks the registered IPv4 address: never go out over IPv6
socket.getaddrinfo = lambda h, p, family=0, *a, **k: _all(h, p, socket.AF_INET, *a, **k)


class LoggedOut(Exception):
    pass


class Kite:
    def __init__(self, mode, key, token=""):
        self.mode, self.key, self.base = mode, key, API[mode]
        self.h = {"X-Kite-Version": "3", "User-Agent": "fundforge"}
        if token:
            self.h["Authorization"] = f"token {key}:{token}"

    def _call(self, path, form=None):
        req = urllib.request.Request(self.base + path, headers=self.h, data=None if form is None else urllib.parse.urlencode(form).encode())
        try:
            with urllib.request.urlopen(req, timeout=25) as r:
                return json.load(r)["data"]
        except urllib.error.HTTPError as e:
            txt = e.read().decode(errors="replace")[:300]
            if e.code == 403 and "TokenException" in txt:
                raise LoggedOut from None
            raise RuntimeError(f"Zerodha said {e.code}: {txt[:200]}") from None

    def session(self, request_token, secret):
        mark = hashlib.sha256((self.key + request_token + secret).encode()).hexdigest()
        return self._call("/session/token", {"api_key": self.key, "request_token": request_token, "checksum": mark})

    def orders(self): return self._call("/orders") or []
    def holdings(self): return self._call("/portfolio/holdings") or []
    def positions(self): return (self._call("/portfolio/positions") or {}).get("net") or []
    def cash(self):
        m = self._call("/user/margins/equity")
        return max(0.0, min(float(m["available"]["live_balance"]), float(m["net"])))
    def ltp(self):
        d = self._call("/quote/ltp?" + "&".join(f"i=NSE:{f}" for f in FUNDS))
        return {f: float(d[f"NSE:{f}"]["last_price"]) for f in FUNDS}
    def buy(self, fund, units, limit):
        return self._call("/orders/regular", {"tradingsymbol": fund, "exchange": "NSE", "transaction_type": "BUY", "order_type": "LIMIT",
                                              "quantity": int(units), "product": "CNC", "price": f"{limit:.2f}", "validity": "DAY",
                                              "tag": "FFZ" + fund[:9]})["order_id"]


def yahoo(now):
    """{fund: price}, and whether every price is from the last 25 minutes and near yesterday's. Zerodha's free plan has no prices."""
    px, fresh = {}, True
    for f in FUNDS:
        u = f"https://query1.finance.yahoo.com/v8/finance/chart/{f}.NS?range=1d&interval=5m"
        with urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"}), timeout=25) as r:
            m = json.load(r)["chart"]["result"][0]["meta"]
        px[f] = float(m["regularMarketPrice"])
        old = float(m.get("chartPreviousClose") or m.get("previousClose") or px[f])
        if abs(px[f] / old - 1) > 0.08:
            raise RuntimeError(f"strange price for {f}: {px[f]} after {old}")
        fresh &= 0 <= now.timestamp() - m["regularMarketTime"] + 60 < 1560
    return px, fresh


def open_now(now):
    return now.weekday() < 5 and 9 * 60 + 25 <= now.hour * 60 + now.minute <= 15 * 60 + 10


def plan(cash, limit, held, px):
    """held {fund: (units, rupees paid)} -> {fund: units to buy}. Never above the cash or the limit, even at the limit price."""
    lim = {f: math.ceil(px[f] * (1 + GAP) * 100 - 1e-9) / 100 for f in FUNDS}
    room = min(limit - sum(c for _, c in held.values()), cash) - SPARE
    buy, val = dict.fromkeys(FUNDS, 0), {f: held.get(f, (0, 0))[0] * px[f] for f in FUNDS}
    if not any(val.values()):                                                 # very first round: one of each, as a test
        if room >= sum(lim.values()):
            return dict.fromkeys(FUNDS, 1), lim
        return {}, lim
    total = sum(val.values()) + max(room, 0)
    while True:
        can = [f for f in FUNDS if lim[f] <= room and val[f] + px[f] <= MOST * total]
        if not can:
            return {f: n for f, n in buy.items() if n}, lim
        f = min(can, key=lambda x: val[x])
        buy[f] += 1; val[f] += px[f]; room -= lim[f]


def look(k, limit, px, wait=time.sleep):
    """One look. Returns (lines, problem or None)."""
    say, mine = [], [o for o in k.orders() if str(o.get("tag") or "").startswith("FFZ")]
    held = {}
    for h in k.holdings():
        if h["tradingsymbol"] in FUNDS:
            n = int(h["quantity"]) + int(h.get("t1_quantity") or 0)
            u, c = held.get(h["tradingsymbol"], (0, 0.0)); held[h["tradingsymbol"]] = (u + n, c + n * float(h["average_price"]))
    for p in k.positions():                                                   # bought today, not in the holdings yet
        if p["tradingsymbol"] in FUNDS and p.get("product") == "CNC" and int(p["quantity"]) > 0:
            u, c = held.get(p["tradingsymbol"], (0, 0.0)); n = int(p["quantity"])
            held[p["tradingsymbol"]] = (u + n, c + n * float(p["average_price"]))
    paid = sum(c for _, c in held.values())
    if not mine:
        buy, lim = plan(k.cash(), limit, held, px)
        if len(buy) > 3 or sum(n * lim[f] for f, n in buy.items()) > limit - paid:
            return say, "the plan is above the limit"
        for f, n in buy.items():
            k.buy(f, n, lim[f]); say.append(f"ORDER: BUY {n} {f} at Rs {lim[f]:,.2f} or less"); wait(1)
        for _ in range(10 if buy else 0):
            wait(3)
            mine = [o for o in k.orders() if str(o.get("tag") or "").startswith("FFZ")]
            if len(mine) == len(buy) and all(o["status"] in ("COMPLETE", "REJECTED", "CANCELLED") for o in mine):
                break
        if buy and len(mine) != len(buy):
            return say, f"{len(buy)} orders sent but Zerodha shows {len(mine)}"
    bad = [o for o in mine if o["status"] == "REJECTED"]
    if bad:
        return say, f"{bad[0]['tradingsymbol']} order refused: {str(bad[0].get('status_message'))[:140]}"
    for o in mine:
        say.append(f"{o['tradingsymbol']}: {int(o.get('filled_quantity') or 0)} of {int(o['quantity'])} bought today ({o['status'].lower()})")
    worth = sum(u * px[f] for f, (u, _) in held.items())
    say.append(f"holds {', '.join(f'{u} {f}' for f, (u, _) in held.items()) or 'nothing'}; paid Rs {paid:,.0f}, "
               f"worth Rs {worth:,.0f}, profit {worth - paid:+,.0f}; limit Rs {limit:,.0f}")
    return say, None


def note(path, lines, head):
    stamp = f"{datetime.now(IST):%d %b %H:%M}  "
    old = [x for x in (path.read_text().splitlines()[1:] if path.exists() else []) if x[:1].isdigit()][-80:]
    path.write_text("\n".join([head, *old, *(stamp + x for x in lines)]) + "\n")
    print("\n".join(lines))


def check(home=Path("data"), out=Path("reports/zerodha_check.txt"), now=None, prices=yahoo):
    now, f = now or datetime.now(IST), Path(home) / "zerodha_pot.json"
    st = json.loads(f.read_text()) if f.exists() else {"clean": []}
    try:
        px, fresh = prices(now)
        a, lim = plan(10_000, 10_000, {}, px)
        first = {x: (n, n * lim[x]) for x, n in a.items()}
        b, _ = plan(10_000 - sum(c for _, c in first.values()), 10_000, first, px)
        spent = sum((a[x] + b.get(x, 0)) * lim[x] for x in FUNDS)
        say = ["prices " + ", ".join(f"{x} {p:,.2f}" for x, p in px.items()) + ("" if fresh and open_now(now) else "  (market closed)"),
               "Rs 10,000 would buy: day 1 " + ", ".join(f"{n} {x}" for x, n in a.items()) + "; day 2 "
               + ", ".join(f"{n} {x}" for x, n in b.items()) + f"; at most Rs {spent:,.0f}"]
        if fresh and open_now(now) and spent <= 10_000 and f"{now:%F}" not in st["clean"]:
            st["clean"].append(f"{now:%F}")
    except Exception as e:
        say, st["clean"] = [f"PROBLEM: {type(e).__name__}: {str(e)[:160]}"], []
    f.parent.mkdir(parents=True, exist_ok=True); f.write_text(json.dumps(st))
    note(Path(out), say + [f"clean check days: {len(st['clean'])} of {CLEAN_DAYS}"], "=== India pot at Zerodha: check only, no account, no orders ===")


def home_of(mode, home=None):
    return Path(home or {"real": "/var/lib/fundforge-zerodha", "practice": "/var/lib/fundforge-zerodha-practice"}[mode])


def keys(mode, etc="/etc/fundforge"):
    if mode == "practice":
        return DEMO
    return dict(x.split("=", 1) for x in (Path(etc) / "zerodha.env").read_text().split() if "=" in x)


def token_day(now):
    return f"{now - timedelta(hours=6):%F}"                                    # a login ends at 6 the next morning


def login(mode, etc="/etc/fundforge", home=None, ask=input, kite=Kite, now=None):
    d, h = keys(mode, etc), home_of(mode, home)
    print("1. Open this in your browser and log in:\n\n   " + LOGIN[mode] + d["KITE_KEY"]
          + "\n\n2. You land on a page that may not load. That is normal. Copy its whole address.")
    m = re.search(r"request_token=([A-Za-z0-9]+)", ask("3. Paste the address here: "))
    if not m:
        print("There is no login in that address. Try again."); return False
    s = kite(mode, d["KITE_KEY"]).session(m.group(1), d["KITE_SECRET"])
    if d["KITE_USER"] and s.get("user_id") != d["KITE_USER"]:
        print("That is a different Zerodha account. Nothing saved."); return False
    h.mkdir(parents=True, exist_ok=True)
    fd = os.open(h / "token", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump({"day": token_day(now or datetime.now(IST)), "token": s["access_token"]}, f)
    print("Logged in until 6 tomorrow morning."); return True


def main(mode, etc="/etc/fundforge", home=None, kite=Kite, now=None, prices=yahoo, wait=time.sleep):
    now, h = now or datetime.now(IST), home_of(mode, home)
    head, off = f"=== India pot at Zerodha ({'REAL MONEY' if mode == 'real' else 'practice server, pretend money'}) ===", h / "OFF"
    if mode == "real" and off.exists():
        return print("real money is OFF:", off.read_text().strip())
    t = json.loads((h / "token").read_text()) if (h / "token").exists() else {}
    if t.get("day") != token_day(now):
        return print("not logged in today: type  fundforge-zerodha login")
    if mode == "real" and not open_now(now):
        return print("the market is closed, nothing to do")
    try:
        k = kite(mode, keys(mode, etc)["KITE_KEY"], t["token"])
        px, fresh = (k.ltp(), True) if mode == "practice" else prices(now)
        if not fresh:
            return note(h / "log.txt", ["prices are old (holiday?): no order"], head)
        say, bad = look(k, float((h / "limit").read_text()) if mode == "real" else 10_000.0, px, wait)
    except LoggedOut:
        return print("Zerodha has logged the bot out: type  fundforge-zerodha login")
    except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
        return note(h / "log.txt", [f"no connection ({type(e).__name__}), trying again next hour"], head)
    except Exception as e:
        say, bad = [], f"{type(e).__name__}: {str(e)[:200]}"
    if bad:
        say.append("PROBLEM: " + bad)
        if mode == "real":
            off.write_text(bad + "\n")
            say.append("Switched OFF. Nothing more is bought until you type  fundforge-zerodha on")
    note(h / "log.txt", say, head)


if __name__ == "__main__":
    a = sys.argv[1:] or ["check"]
    if a[0] == "login" and len(a) == 2 and a[1] in API:
        sys.exit(0 if login(a[1]) else 1)
    main(a[0]) if a[0] in API else check()
