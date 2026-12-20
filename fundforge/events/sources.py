"""Where company events come from (all companies, big and small).

India  - BSE corporate announcements (official filings every listed company must
         make, with the exact time): orders/contracts won, acquisitions, credit
         ratings, press releases.
US     - SEC EDGAR full-text search of 8-K filings and their press releases
         ("awarded a contract", "purchase order", "FDA approval", ...).
US gov - USAspending.gov: every Defense Department contract action with its date
         and amount (the DoD announces contracts of $7.5M+ at 5 pm ET that day).

Each fetcher returns a list of dicts:
  {market, ticker, ts (pandas Timestamp, local exchange time), source, kind,
   direction, strength, amount_local, headline}
Network failures are logged and skipped; they never raise.
"""
from __future__ import annotations

import logging
import re
import time
from datetime import date, timedelta

import pandas as pd
import requests

from .classify import NOT_BUSINESS_ORDER, Event, classify, parse_amount, to_local

log = logging.getLogger(__name__)
UA_BROWSER = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
              "(KHTML, like Gecko) Chrome/131.0 Safari/537.36")

# ------------------------------------------------------------------ India (BSE)
BSE_API = "https://api.bseindia.com/BseIndiaAPI/api/AnnSubCategoryGetData/w"
BSE_SUBCATS = [
    ("Company Update", "Award of Order / Receipt of Order"),
    ("Company Update", "Acquisition"),
    ("Company Update", "Credit Rating"),
    ("Company Update", "Press Release / Media Release"),
]


def _bse_session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": UA_BROWSER, "Accept": "application/json, text/plain, */*",
                      "Referer": "https://www.bseindia.com/", "Origin": "https://www.bseindia.com"})
    return s


def fetch_bse(start: date, end: date, subcats=BSE_SUBCATS, pause: float = 2.5,
              session: requests.Session | None = None) -> list[dict]:
    s = session or _bse_session()
    out: list[dict] = []
    refused = 0
    for cat, sub in subcats:
        d0 = start
        while d0 <= end:
            d1 = min(d0 + timedelta(days=6), end)
            page = 1
            while True:
                params = {"pageno": page, "strCat": cat, "strPrevDate": d0.strftime("%Y%m%d"),
                          "strScrip": "", "strSearch": "P", "strToDate": d1.strftime("%Y%m%d"),
                          "strType": "C", "subcategory": sub}
                rows, r = [], None
                try:
                    r = s.get(BSE_API, params=params, timeout=30)
                    if r.status_code == 403:
                        refused += 1
                        log.warning("BSE refused access (HTTP 403) for %s %s", sub, d0)
                        if refused >= 3:
                            log.warning("BSE blocks this server; not retrying (respecting the block)")
                            return out
                    else:
                        rows = r.json().get("Table") or []
                        refused = 0
                except Exception as e:
                    log.warning("BSE fetch failed %s %s p%d: %s", sub, d0, page, e)
                for x in rows:
                    ev = _bse_event(x, sub)
                    if ev:
                        out.append(ev)
                if len(rows) < 50 or page >= 40:
                    break
                page += 1
                time.sleep(pause)
            d0 = d1 + timedelta(days=1)
            time.sleep(pause)
        log.info("BSE %s: %d events so far", sub, len(out))
    return out


def _bse_event(x: dict, sub: str) -> dict | None:
    head = " ".join(str(x.get("HEADLINE") or "").split())
    more = " ".join(str(x.get("MORE") or "").split())
    text = f"{head} {more}".strip()
    code = x.get("SCRIP_CD")
    ts = pd.to_datetime(x.get("NEWS_DT") or x.get("DT_TM"), errors="coerce")
    if not code or ts is pd.NaT or pd.isna(ts):
        return None
    if sub.startswith("Award of Order"):
        if NOT_BUSINESS_ORDER.search(text):
            return None
        ev = classify(text)
        if ev is None or ev.kind not in ("order_win", "gov_contract"):
            ev = Event("order_win", +1, 0.5)  # filed under orders; headline often just says so
    elif sub == "Acquisition":
        ev = Event("acquisition_by_company", +1, 0.3)
    else:
        ev = classify(text)
        if ev is None:
            return None
        if sub == "Credit Rating" and ev.kind not in ("upgrade", "downgrade"):
            return None
    return {"market": "NSE", "ticker": f"{code}.BO", "name": x.get("SLONGNAME"), "ts": ts,
            "source": "BSE", "kind": ev.kind, "direction": ev.direction, "strength": ev.strength,
            "amount_local": to_local(parse_amount(text), "INR"), "headline": text[:300]}


# ------------------------------------------------------------------ US (SEC EDGAR)
EFTS = "https://efts.sec.gov/LATEST/search-index"
SEC_QUERIES = [
    ('"awarded a contract"', "gov_or_order"), ('"was awarded a"', "gov_or_order"),
    ('"contract award"', "gov_or_order"), ('"purchase order"', "order_win"),
    ('"received an order"', "order_win"), ('"secured a contract"', "gov_or_order"),
    ('"FDA approval"', "approval"), ('"strategic partnership"', "partnership"),
    ('"raises guidance"', "results_good"), ('"record revenue"', "results_good"),
    ('"definitive agreement to be acquired"', "acquisition_target"),
    ('"share repurchase program"', "buyback"),
]
TICKER_RX = re.compile(r"\(([A-Z][A-Z.\-]{0,6})(?:,\s*[A-Z.\-]+)*\)\s*\(CIK")


def fetch_sec(start: date, end: date, user_agent: str, pause: float = 0.25) -> list[dict]:
    s = requests.Session()
    s.headers.update({"User-Agent": user_agent, "Accept": "application/json",
                      "Accept-Encoding": "gzip, deflate", "Host": "efts.sec.gov"})
    out: list[dict] = []
    seen: set[tuple] = set()
    fails = 0
    for q, kind in SEC_QUERIES:
        d0 = start
        while d0 <= end:
            d1 = min(d0 + timedelta(days=30), end)
            frm = 0
            while True:
                params = {"q": q, "forms": "8-K", "dateRange": "custom", "startdt": d0.isoformat(),
                          "enddt": d1.isoformat(), "from": frm}
                r = None
                try:
                    r = s.get(EFTS, params=params, timeout=30)
                    hits = r.json().get("hits", {}).get("hits", [])
                except Exception as e:
                    log.warning("SEC search failed %s %s: HTTP %s %r", q, d0, getattr(r, "status_code", "?"),
                                (getattr(r, "text", "") or "")[:160])
                    hits = []
                    fails += 1
                    if fails >= 5:
                        log.warning("SEC search keeps failing; skipping SEC")
                        return out
                for h in hits:
                    src = h.get("_source", {})
                    names = " ".join(src.get("display_names") or [])
                    m = TICKER_RX.search(names)
                    fd = src.get("file_date")
                    if not m or not fd:
                        continue
                    tkr = m.group(1).replace(".", "-")
                    key = (tkr, fd, kind)
                    if key in seen:
                        continue
                    seen.add(key)
                    k = kind
                    if kind == "gov_or_order":
                        k = "gov_contract" if src.get("sics") and any(
                            str(x).startswith(("37", "38", "87")) for x in src.get("sics")) else "order_win"
                    out.append({"market": "US", "ticker": tkr, "name": names[:80],
                                "ts": pd.Timestamp(fd), "date_only": True, "source": "SEC", "kind": k,
                                "direction": -1 if k in ("results_bad",) else +1, "strength": 0.5,
                                "amount_local": None, "headline": f"{q} in 8-K ({','.join(src.get('items') or [])})"})
                if len(hits) < 100 or frm >= 900:
                    break
                frm += 100
                time.sleep(pause)
            d0 = d1 + timedelta(days=1)
            time.sleep(pause)
        log.info("SEC %s: %d events so far", q, len(out))
    return out


# ------------------------------------------------------------------ US Defense contracts
USASPENDING = "https://api.usaspending.gov/api/v2/search/spending_by_transaction/"
DOD_RECIPIENTS = {
    "RTX": ["RAYTHEON", "PRATT & WHITNEY", "COLLINS AEROSPACE"], "LMT": ["LOCKHEED MARTIN"],
    "NOC": ["NORTHROP GRUMMAN"], "GD": ["GENERAL DYNAMICS", "ELECTRIC BOAT", "BATH IRON WORKS"],
    "BA": ["BOEING"], "HII": ["HUNTINGTON INGALLS"], "LHX": ["L3HARRIS", "L3 TECHNOLOGIES", "HARRIS CORP"],
    "LDOS": ["LEIDOS"], "BAH": ["BOOZ ALLEN HAMILTON"], "SAIC": ["SCIENCE APPLICATIONS INTERNATIONAL"],
    "KTOS": ["KRATOS"], "AVAV": ["AEROVIRONMENT"], "MRCY": ["MERCURY SYSTEMS"], "CACI": ["CACI"],
    "TXT": ["TEXTRON", "BELL TEXTRON"], "BWXT": ["BWX"], "PLTR": ["PALANTIR"], "HON": ["HONEYWELL"],
    "GE": ["GE AEROSPACE", "GENERAL ELECTRIC"], "OSK": ["OSHKOSH"], "CW": ["CURTISS-WRIGHT"],
}


def fetch_dod(start: date, end: date, min_amount: float = 25e6, pause: float = 0.3) -> list[dict]:
    s = requests.Session()
    s.headers.update({"User-Agent": UA_BROWSER, "Content-Type": "application/json"})
    out: list[dict] = []
    for tkr, names in DOD_RECIPIENTS.items():
        rows: list[dict] = []
        for y0 in range(start.year, end.year + 1):
            a, b = max(start, date(y0, 1, 1)), min(end, date(y0, 12, 31))
            page = 1
            while True:
                body = {"filters": {"award_type_codes": ["A", "B", "C", "D"],
                                    "time_period": [{"start_date": a.isoformat(), "end_date": b.isoformat()}],
                                    "recipient_search_text": names,
                                    "agencies": [{"type": "awarding", "tier": "toptier", "name": "Department of Defense"}],
                                    "award_amounts": [{"lower_bound": min_amount}]},
                        "fields": ["Action Date", "Transaction Amount", "Recipient Name", "Award ID",
                                   "Transaction Description"],
                        "sort": "Transaction Amount", "order": "desc", "limit": 100, "page": page}
                try:
                    r = s.post(USASPENDING, json=body, timeout=60)
                    j = r.json()
                    res = j.get("results") or []
                except Exception as e:
                    log.warning("USAspending failed %s %s: %s", tkr, y0, e)
                    break
                res = [x for x in res if (x.get("Transaction Amount") or 0) >= min_amount]
                rows += res
                if not j.get("page_metadata", {}).get("hasNext") or len(res) < 100 or page >= 10:
                    break
                page += 1
                time.sleep(pause)
            time.sleep(pause)
        df = pd.DataFrame(rows)
        if df.empty:
            continue
        df = df.groupby("Action Date").agg(amount=("Transaction Amount", "sum"),
                                           desc=("Transaction Description", "first")).reset_index()
        for _, x in df.iterrows():
            out.append({"market": "US", "ticker": tkr, "name": names[0], "ts": pd.Timestamp(x["Action Date"]) +
                        pd.Timedelta(hours=17), "source": "DoD", "kind": "gov_contract", "direction": +1,
                        "strength": 0.6, "amount_local": float(x["amount"]) / 1e6,
                        "headline": f"DoD ${x['amount'] / 1e6:,.0f}M: {str(x['desc'])[:120]}"})
        log.info("DoD %s: %d contract days", tkr, len(df))
    return out
