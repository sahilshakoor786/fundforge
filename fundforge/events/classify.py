"""Reads a news headline or company announcement and says what kind of event it is.

classify(text) -> Event(kind, direction, strength) or None
parse_amount(text) -> (amount, currency) with amounts in crore INR or million USD

Rule-based on purpose: it is fast, free, runs on a 1 GB server, and every rule
can be tested against years of past announcements (see events/study.py).
"""
from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass
class Event:
    kind: str          # e.g. order_win, gov_contract, partnership, approval, results_good
    direction: int     # +1 good for the price, -1 bad
    strength: float    # 0..1 rough confidence that it matters


def _rx(p: str) -> re.Pattern:
    return re.compile(p, re.I)


# Legal / tax "orders" are not business orders (Indian filings use "order" for both).
NOT_BUSINESS_ORDER = _rx(
    r"\b(gst|tax|income[- ]tax|customs|court|tribunal|nclt|nclat|sat\b|sebi|supreme|high court|"
    r"\bsc\b order|penalt|demand notice|assessment|drc-?0|show cause|arbitra|adjudicat|"
    r"commissioner|appellate|ruling|judgement|judgment|order dated|dropping of proceedings)")
ORDER_WORDS = _rx(r"\b(orders?|contracts?|loa|letter of (award|intent)|work orders?|purchase orders?|"
                  r"tender|mandate|deal worth|supply agreement)\b")
WIN_WORDS = _rx(r"\b(receiv\w*|receipt|bag\w*|wins?|won|secur\w*|award\w*|grant\w*|clinch\w*|obtain\w*|"
                r"selected|lands?|inflow|bags|emerged as (the )?l-?1|lowest bidder)\b")
GOV_WORDS = _rx(r"\b(government|govt|ministry|defen[cs]e|army|navy|air force|military|railways?|"
                r"nhai|dod|department of|federal|pentagon|state of|municipal|isro|drdo|nasa|"
                r"u\.?s\.? (army|navy|air force)|psu|public sector|indian railways|metro rail)\b")
BIG_PARTNERS = _rx(r"\b(nvidia|microsoft|google|alphabet|amazon|aws|apple|meta|openai|anthropic|"
                   r"tesla|reliance|tata|infosys|samsung|boeing|airbus|lockheed|saudi aramco)\b")

RULES: list[tuple[str, int, float, re.Pattern]] = [
    ("mgmt_return", +1, 0.7, _rx(r"\b(ceo|founder|chairman|managing director)\b.{0,40}\b(reinstated|returns?|rejoins?|is back|comes back|"
                                  r"brought back)\b|\b(reinstate[sd]?|returns?|rejoins?|is back|back as|brings?\b.{0,30}\bback)\b.{0,40}\b(ceo|founder)\b")),
    ("acquisition_target", +1, 0.9, _rx(r"\b(to be acquired|agrees? to be acquired|takeover (offer|bid)|open offer|"
                                         r"buyout offer|to be bought)\b")),
    ("approval", +1, 0.7, _rx(r"\b(fda approv\w*|usfda approv\w*|receives? (final )?approval|approval (from|for)|"
                               r"eir|clearance from|patent granted|grant of patent|ce mark)\b")),
    ("results_good", +1, 0.6, _rx(r"\b(record (revenue|profit|sales|quarter)|beats? (estimates|expectations)|"
                                   r"profit (jumps|rises|surges|soars|doubles)|raises? (guidance|outlook|forecast)|"
                                   r"upgrades? (guidance|outlook))\b")),
    ("results_bad", -1, 0.6, _rx(r"\b(miss(es)? (estimates|expectations)|profit (falls|drops|plunges|slumps)|"
                                  r"cuts? (guidance|outlook|forecast)|loss widens|warns? on profit|profit warning)\b")),
    ("upgrade", +1, 0.5, _rx(r"\b(upgrade[sd]?( to)? (buy|outperform|overweight)|price target (raised|hiked)|"
                              r"rating (upgraded|revised upward)|outlook (revised to )?positive)\b")),
    ("downgrade", -1, 0.5, _rx(r"\b(downgrade[sd]?|price target (cut|lowered)|rating (downgraded|revised downward)|"
                                r"outlook (revised to )?negative|placed on (credit )?watch negative)\b")),
    ("buyback", +1, 0.5, _rx(r"\b(buy[- ]?back|share repurchase|repurchase program|special dividend|bonus issue|stock split)\b")),
    # damage to the business itself: the only news that justifies selling into a panic
    ("fraud_default", -1, 0.9, _rx(r"\b(fraud|default(s|ed)? on|defaults? in|insolvency|bankruptcy|chapter 11|delist\w*|"
                                    r"accounting irregular\w*|restate\w*|raid(ed|s)?|licen[cs]e (cancel|revok|suspend)\w*|"
                                    r"banned by|ban on .{0,20}(company|firm|shares)|trading suspended|going concern)\b")),
    ("legal_trouble", -1, 0.6, _rx(r"\b(lawsuit|sued|probe|investigation|subpoena|show[- ]cause|penalt(y|ies) of)\b")),
    ("mgmt_exit", -1, 0.4, _rx(r"\b(ceo|cfo|managing director|chairman|md|founder|chief executive)\b.{0,30}\b(resign\w*|steps? down|"
                                r"quits?|exit\w*|sacked|fired|ousted|removed)\b|"
                                r"\b(resign\w*|steps? down|quits?)\b.{0,30}\b(as|from)\b.{0,25}\b(ceo|cfo|md|chairman|chief executive)\b|"
                                r"\b(ousts?|fires|sacks|removes)\b.{0,30}\b(ceo|cfo|md|chairman|chief executive)\b")),
    ("accident", -1, 0.5, _rx(r"\b(recall\w*|fire (at|in|broke)|explosion|accident at|plant shutdown|halts? production|cyber ?attack)\b")),
    ("partnership", +1, 0.4, _rx(r"\b(partnership|partners with|collaborat\w*|tie[- ]up|mou\b|memorandum of understanding|"
                                  r"strategic alliance|joint venture|teams? up)\b")),
]


PLANNED_EXIT = _rx(r"\b(retire\w*|planned|succession plan\w*|transition plan|next year|at the end of|by (the )?(year|fiscal)[- ]end|"
                   r"term ends|will step down (in|at|after|on)|to step down (in|at|after|next)|after .{0,15}years|successor named)\b")
SUDDEN_EXIT = _rx(r"\b(effective immediately|with immediate effect|abrupt\w*|oust\w*|sack\w*|fire[sd]?|removed|amid|scandal|probe)\b")
# who reports it: company / exchange announcements count as confirmed on their own
PRIMARY_SOURCES = _rx(r"(prnewswire|businesswire|globenewswire|accesswire|sec\.gov|bseindia|nseindia|hkexnews|"
                      r"investor\.|ir\.|newsroom|press release)")


def classify(text: str) -> Event | None:
    t = " ".join(str(text or "").split())
    if not t:
        return None
    ev = _classify(t)
    if ev and ev.kind == "mgmt_exit":
        if PLANNED_EXIT.search(t) and not SUDDEN_EXIT.search(t):
            return Event("mgmt_change_planned", 0, 0.1)      # orderly handover: not a shock
        if SUDDEN_EXIT.search(t):
            return Event("mgmt_exit", -1, 0.7)
    return ev


def kind_bucket(kind: str | None) -> str | None:
    """Kinds as the news model counts them (keeps its inputs stable as rules evolve)."""
    return {"fraud_default": "legal_trouble", "mgmt_change_planned": None}.get(kind, kind)


def _classify(t: str) -> Event | None:
    # Business orders and contracts first: the most common price-moving filing in India.
    if ORDER_WORDS.search(t) and WIN_WORDS.search(t) and not NOT_BUSINESS_ORDER.search(t):
        if GOV_WORDS.search(t):
            return Event("gov_contract", +1, 0.7)
        return Event("order_win", +1, 0.6)
    for kind, d, s, rx in RULES:
        if rx.search(t):
            if kind == "partnership" and BIG_PARTNERS.search(t):
                return Event("partnership_big_name", +1, 0.6)
            return Event(kind, d, s)
    return None


_NUM = r"(\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
INR_RX = re.compile(r"(?:inr|rs\.?|₹)\s*" + _NUM + r"\s*(crores?|cr\b|lakhs?|lacs?|million|mn\b|billion|bn\b)?", re.I)
INR_UNIT_RX = re.compile(_NUM + r"\s*(crores?|cr\b)", re.I)
USD_RX = re.compile(r"(?:usd|us\$|\$)\s*" + _NUM + r"\s*(million|mn\b|m\b|billion|bn\b|b\b)?", re.I)


def _f(x: str) -> float:
    return float(x.replace(",", ""))


def parse_amount(text: str) -> tuple[float, str] | None:
    """Largest money amount in the text: ('INR', crore) or ('USD', million)."""
    t = str(text or "")
    best: tuple[float, str] | None = None
    for m in INR_RX.finditer(t):
        v, unit = _f(m.group(1)), (m.group(2) or "").lower()
        if unit.startswith("cr"):
            cr = v
        elif unit.startswith(("lakh", "lac")):
            cr = v / 100
        elif unit in ("million", "mn"):
            cr = v / 10
        elif unit in ("billion", "bn"):
            cr = v * 100
        else:
            cr = v / 1e7  # plain rupees
        if best is None or (best[1] == "INR" and cr > best[0]):
            best = (cr, "INR")
    if best is None:
        for m in INR_UNIT_RX.finditer(t):
            cr = _f(m.group(1))
            if best is None or cr > best[0]:
                best = (cr, "INR")
    for m in USD_RX.finditer(t):
        v, unit = _f(m.group(1)), (m.group(2) or "").lower()
        mn = v * 1000 if unit in ("billion", "bn", "b") else v if unit in ("million", "mn", "m") else v / 1e6
        if best is None:
            best = (mn, "USD")
        elif best[1] == "USD" and mn > best[0]:
            best = (mn, "USD")
    return best


def to_local(amount: tuple[float, str] | None, currency: str, usd_inr: float = 85.0) -> float | None:
    """Amount in the market's own units: INR crore for India, USD million for US."""
    if not amount:
        return None
    v, cur = amount
    if currency == "INR":
        return v if cur == "INR" else v * usd_inr / 10      # USD mn -> INR cr
    return v if cur == "USD" else v * 10 / usd_inr          # INR cr -> USD mn
