"""`ipo-desk`: the one rule that passed (reports/ipo_lab.txt), run on paper with its own Rs 15,000.

Two looks every weekday. 2:40 pm: brokers want applications before 3 pm on the last day (later ones go through only
if possible), so an APPLY here could really have been done. 4:05 pm: big funds have finished bidding (they stop at
4 pm); an APPLY that appears only now is marked LATE, because in real life it might not have gone through.
  1. which main-board IPOs close today?
  2. APPLY for one lot only if big funds bid at least 10 times their shares AND at least 3 times as hard as
     small investors; one application at a time (two on one day: the one big funds want more).
  3. after the draw: win or lose the lottery with the registrar's real odds (a fixed random number per IPO, so
     it can't be redrawn); a win is sold at the real listing-day opening price, after costs.
Paper only. The site is read gently: the list page, then one page per IPO that needs it (it answered "too many
requests" during the big test, so there is a hard cap of 8 pages a run). JSW group IPOs are never touched.
"""
from __future__ import annotations

import json
import random
import re
from datetime import date, datetime, timedelta
from pathlib import Path

from .backtest.ipo_lab import FEE, N, PCT, Blocked, Pages, num, parse_list, parse_subs, text_of

POT = 15_000.0
MON = {m: i + 1 for i, m in enumerate("Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split())}


def closing_dates(page: str, today: date) -> list[dict]:
    """Every IPO on the list page that has a bidding window: link, name, last bidding day."""
    out, seen = [], set()
    for tr in re.findall(r"(?s)<tr\b.*?</tr>", page):
        a = re.search(r'href="[^"]*/ipo/([a-z0-9-]+)"', tr)
        if not a or a.group(1) in seen:
            continue
        t = text_of(tr)
        w = re.search(r"(\d{1,2})(?: ([A-Z][a-z]{2}))?(?:,? \d{4})? ?(?:-|–|to) ?(\d{1,2}) ([A-Z][a-z]{2}),?(?: (\d{4}))?", t)
        if not w or w.group(4) not in MON:
            continue
        y = int(w.group(5) or today.year)
        end = date(y, MON[w.group(4)], int(w.group(3)))
        lot = re.search(rf"₹ ?{N}", t[w.end():])
        seen.add(a.group(1))
        out.append({"slug": a.group(1), "name": re.split(r" IPO\b", t)[0].strip()[:60], "closes": end.isoformat(),
                    "lot": num(lot.group(1)) if lot and 5000 < num(lot.group(1)) < 16000 else None})
    return out


def live_demand(page: str) -> dict | None:
    """Demand while bidding is still open (the page words it differently before the close)."""
    s = parse_subs(page)
    if s:
        return s
    t = text_of(page)
    q = re.search(rf"\(QIBs?\) have (?:been )?subscribed ?{N} ?x", t)
    r = re.search(rf"bids for ?{N} ?x", t)
    lot = re.search(rf"1 lot \(₹ ?{N}\)", t)
    if not q or not r:
        return None
    return {"qib": num(q.group(1)), "retail": num(r.group(1)), "lot": num(lot.group(1)) if lot else None}


def decide(qib: float, retail: float, slug: str) -> tuple[bool, str]:
    if "jsw" in slug:
        return False, "JSW group: never"
    if qib < 10:
        return False, "big funds not keen enough (need 10x)"
    if qib < 3 * retail:
        return False, "too crowded with small investors"
    return True, "big funds want it far more than small investors"


def settle(a: dict, odds: float, opened: float | None, issue: float | None) -> dict:
    """The draw (fixed per IPO), then the sale."""
    if "drawn" not in a:
        a["odds"] = odds
        a["drawn"] = random.Random("ipo:" + a["slug"]).random() < odds
        a["status"] = "drawn, waiting to list" if a["drawn"] else "not drawn, money free"
        if not a["drawn"]:
            a["money"] = 0.0
    if a["drawn"] and opened and issue and "money" not in a:
        lot = a.get("lot") or 14_800.0
        out = lot * opened / issue
        a.update(money=round(out - lot - FEE - PCT * out, 2), gain=round(opened / issue - 1, 4), status="sold at listing")
    return a


def busy(apps: list[dict], today: date) -> dict | None:
    """The application that still blocks the money, if any."""
    for a in apps:
        if a["decision"] != "APPLY" or "money" in a and a.get("drawn"):
            continue
        if a.get("drawn") or ("drawn" not in a and date.fromisoformat(a["closes"]) + timedelta(days=2) > today):
            return a
    return None


def by_hand(apps: list[dict], seen: list[dict], today: date) -> None:
    """Second source: numbers read by hand from other public pages (config/ipo_seen.json)."""
    known = {a["slug"]: a for a in apps}
    for i in sorted(seen, key=lambda x: (x["closes"], -float(x["qib"]))):
        a = known.get(i["slug"])
        if a is None:
            end = date.fromisoformat(i["closes"])
            t = datetime.fromisoformat(i["seen"])
            if end > today:
                continue
            yes, why = decide(float(i["qib"]), float(i["retail"]), i["slug"])
            b = busy(apps, end)
            if yes and (t.date() > end or (t.date() == end and t.hour >= 17)):
                yes, why = False, "rule says yes, but the numbers were read after bidding closed"
            elif yes and b:
                yes, why = False, f"rule says yes, but the money is still in {b['name']}"
            a = {k: i.get(k) for k in ("slug", "name", "closes", "qib", "retail", "lot")}
            a.update(decision="APPLY" if yes else "SKIP", why=why, source=i.get("source"), seen=i["seen"])
            if yes:
                a["late"] = t.date() == end and t.hour >= 15
            apps.append(a)
        if a["decision"] == "APPLY" and "money" not in a and i.get("odds") is not None:
            settle(a, float(i["odds"]), i.get("open"), i.get("issue"))


def run(store, pages, today: date, open_now: bool = True, seen: list[dict] = (), early: bool = False) -> str:
    desk = store.kv_get("ipo_desk") or {"since": today.isoformat(), "apps": []}
    apps, notes, left = desk["apps"], [], 7
    by_hand(apps, list(seen), today)
    for a in apps:                                             # 24 Dec: read at 10:35 am because of a wrong clock setting
        if a["closes"] == "2026-12-24" and a["decision"] == "SKIP":
            a.update(decision="MISSED", why="read in the morning by mistake, before the big funds bid; does not count")
    try:
        page = pages.get("/mainboard-ipos")
        listed = {r["slug"]: r for r in parse_list(page) if r["listed"].date() <= today}
        for a in apps:                                         # results first
            if a["decision"] != "APPLY" or "money" in a or date.fromisoformat(a["closes"]) >= today:
                continue
            odds = a.get("odds")
            if odds is None and left > 0:
                left -= 1
                s = parse_subs(pages.get(f"/ipo-subscription/{a['slug']}"))
                odds = s and s["odds"]
                if s and s.get("lot"):
                    a["lot"] = s["lot"]
            if odds is not None:
                r = listed.get(a["slug"])
                settle(a, odds, r and r["open"], r and r["issue"])
        waiting = {a["slug"]: a for a in apps if a["decision"] == "WAIT"}
        known = {a["slug"] for a in apps if a["decision"] != "WAIT"}
        rows = closing_dates(page, today)
        if not rows:
            notes.append("could not read any bidding dates on the list page")
        new = []
        for i in rows:
            if i["closes"] != today.isoformat() or i["slug"] in known or left <= 0:
                continue
            left -= 1
            s = live_demand(pages.get(f"/ipo-subscription/{i['slug']}"))
            if not s:
                notes.append(f"{i['name']}: demand not readable, skipped")
                continue
            yes, why = decide(s["qib"], s["retail"], i["slug"])
            first = waiting.get(i["slug"])
            if first:
                apps.remove(first)
            a = {**i, "qib": s["qib"], "retail": s["retail"], "lot": s.get("lot") or i["lot"],
                 "decision": "APPLY" if yes else "WAIT" if early and "jsw" not in i["slug"] else "SKIP", "why": why}
            if first:
                a["early"] = {"qib": first["qib"], "retail": first["retail"]}
            if yes:
                a["late"] = not early
            new.append(a)
        for a in sorted(new, key=lambda x: -x["qib"]):
            if a["decision"] == "APPLY":
                b = busy(apps, today)
                if b:
                    a.update(decision="SKIP", why=f"rule says yes, but the money is still in {b['name']}")
                elif not open_now:
                    a.update(decision="SKIP", why="rule says yes, but bidding had already closed when checked")
            apps.append(a)
    except Blocked as e:
        notes.append(f"the site asked to stop ({e}); no check today")
    except Exception as e:
        notes.append(f"check failed: {type(e).__name__}: {e}")
    store.kv_set("ipo_desk", desk)
    return render(desk, today, notes)


def render(desk: dict, today: date, notes: list[str] = ()) -> str:
    apps = desk["apps"]
    did = [a for a in apps if a["decision"] == "APPLY"]
    done = [a for a in did if "money" in a]
    L = [f"IPO DESK (paper, own Rs {POT:,.0f}) checked {today.isoformat()}",
         f"  profit since {desk['since']}: Rs {sum(a['money'] for a in done):+,.0f}   applied {len(did)}, drawn "
         f"{sum(1 for a in did if a.get('drawn'))}, waiting {len(did) - len(done)}"]
    real = [a for a in done if not a.get("late")]
    if any(a.get("late") for a in did):
        L.append(f"  of that, from applications that were possible before 3 pm: Rs {sum(a['money'] for a in real):+,.0f}")
    now = [a for a in apps if a["closes"] == today.isoformat()]
    unread = any("no check today" in n or "check failed" in n or "could not read" in n for n in notes)
    L.append("  closing today: " + ("" if now else "NOT CHECKED (see note)" if unread else "none"))
    for a in now:
        L.append(f"    {a['decision']:<5}{' (LATE)' if a.get('late') else ''} {a['name']}: big funds {a['qib']:.1f}x, small investors {a['retail']:.1f}x, "
                 f"one lot Rs {a['lot'] or 0:,.0f} - {a['why']}")
    old = [a for a in did if a["closes"] != today.isoformat()][-6:]
    if old:
        L.append("  earlier applications:")
    for a in old:
        L.append(f"    {a['name']} (closed {a['closes']}): {a.get('status', 'waiting for the draw')}"
                 + (f", odds {a['odds'] * 100:.0f}%" if "odds" in a else "") + (f", Rs {a['money']:+,.0f}" if "money" in a else ""))
    L += [f"  note: {n}" for n in notes]
    return "\n".join(L) + "\n"


def cmd_ipo_desk(cfg, args) -> None:
    from zoneinfo import ZoneInfo

    from .engine import Engine
    now = datetime.now(ZoneInfo("Asia/Kolkata"))
    f = Path("config/ipo_seen.json")
    seen = json.loads(f.read_text())["ipos"] if f.exists() else []
    txt = run(Engine(cfg).store, Pages(Path("data/ipo")), now.date(), open_now=now.hour < 17, seen=seen,
              early=args.early or now.hour < 15)     # big funds bid in the last hours: never a final SKIP before 3 pm
    Path(args.out).write_text(txt)
    print(txt)
