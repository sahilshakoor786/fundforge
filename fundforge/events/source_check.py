"""`source-check`: which news / opinion sources answer from this server (one request each)."""
from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path

import requests

UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36"}
CHECKS = [
    ("GDELT news (all companies, 3 months)", "GET",
     "https://api.gdeltproject.org/api/v2/doc/doc?query=%22Nvidia%22&mode=ArtList&format=json&maxrecords=5&timespan=7d", UA),
    ("Google News RSS", "GET", "https://news.google.com/rss/search?q=%22Nvidia%22+stock+when:2d&hl=en-US&gl=US&ceid=US:en", UA),
    ("Yahoo Finance RSS", "GET", "https://feeds.finance.yahoo.com/rss/2.0/headline?s=NVDA&region=US&lang=en-US", UA),
    ("StockTwits public opinion (US)", "GET", "https://api.stocktwits.com/api/2/streams/symbol/NVDA.json", UA),
    ("Reddit public opinion", "GET", "https://www.reddit.com/r/stocks/search.json?q=NVDA&restrict_sr=1&sort=new&limit=5",
     {"User-Agent": "FundForge/1.0 (research; github.com/sahilshakoor786/fundforge)"}),
    ("SEC EDGAR full-text search", "GET",
     "https://efts.sec.gov/LATEST/search-index?q=%22purchase%20order%22&forms=8-K&dateRange=custom&startdt=2025-03-01&enddt=2025-03-31",
     {"User-Agent": "FundForge Research sahilshakoor786@users.noreply.github.com"}),
    ("SEC EDGAR company filings", "GET", "https://data.sec.gov/submissions/CIK0001045810.json",
     {"User-Agent": "FundForge Research sahilshakoor786@users.noreply.github.com"}),
    ("USAspending (US gov contracts)", "GET", "https://api.usaspending.gov/api/v2/references/toptier_agencies/", UA),
    ("BSE announcements (India)", "GET",
     "https://api.bseindia.com/BseIndiaAPI/api/AnnSubCategoryGetData/w?pageno=1&strCat=-1&strPrevDate=20251201&strScrip=500510&strSearch=P&strToDate=20251205&strType=C&subcategory=-1",
     dict(UA, Referer="https://www.bseindia.com/")),
    ("NSE equity list (India)", "GET", "https://archives.nseindia.com/content/equities/EQUITY_L.csv", UA),
    ("Economic Times markets RSS (India)", "GET", "https://economictimes.indiatimes.com/markets/rssfeeds/1977021501.cms", UA),
    ("Moneycontrol business RSS (India)", "GET", "https://www.moneycontrol.com/rss/business.xml", UA),
]


def cmd_source_check(cfg, args) -> None:
    lines = [f"source check {datetime.now():%Y-%m-%d %H:%M}"]
    for name, method, url, headers in CHECKS:
        try:
            r = requests.request(method, url, headers=headers, timeout=20)
            body = r.text[:80].replace("\n", " ")
            ok = r.status_code == 200 and not body.lstrip().lower().startswith(("<!doctype html", "<html"))
            if "rss" in url or url.endswith(".cms") or url.endswith(".xml"):
                ok = r.status_code == 200 and ("<rss" in r.text[:500] or "<feed" in r.text[:500] or "<?xml" in r.text[:100])
            if url.endswith(".csv"):
                ok = r.status_code == 200 and "SYMBOL" in r.text[:200]
            lines.append(f"{'OK  ' if ok else 'FAIL'} {name}: HTTP {r.status_code} {body!r}")
        except Exception as e:
            lines.append(f"FAIL {name}: {type(e).__name__} {str(e)[:80]}")
        time.sleep(1)
    txt = "\n".join(lines) + "\n"
    Path(args.out).write_text(txt)
    print(txt)
