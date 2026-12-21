# How the daily FundForge report is sent (paper run, 21–24 Dec 2026)

Sahil wants **money first**: value, profit/loss today and since start, against the index,
holdings with their P&L, trades. No research notes, no fix lists, no explanations.

## Email (every report)
1. Read the day's JSON files with the cloud browser (port 80, works without his PC):
   `http://65-20-94-189.sslip.io/bef6c085638f7e9a67a133ef/daily/`
   - main bot: `<date>_NSE.json`, `<date>_HK.json`, `<date>_US.json` (US file is dated the US trading day,
     written ~02:50 IST the next morning)
   - news trader: `<date>_NSE_EV.json`, `<date>_HK_EV.json`, `<date>_US_EV.json`
   - exchange rates: `fx_to_inr` inside the main JSON (if missing, look up USD/INR and HKD/INR once).
2. Save each file's text exactly as shown into `/home/claude/mail/<name>.json`
   (un-escape `\"` to `"`; keep every number as written).
3. Render:
   ```
   cd /home/claude/ff_repo && python3 -m fundforge email-render \
     --main /home/claude/mail/<..>_NSE.json /home/claude/mail/<..>_HK.json /home/claude/mail/<..>_US.json \
     --news /home/claude/mail/<..>_EV.json ... --title "Day N · <Weekday> <D> Dec 2026" \
     --fx '{"USD": <rate>, "HKD": <rate>}' --log-url https://claude.ai/artifact/QwfkwASr9nZCHr3N5jLikd \
     --out /home/claude/mail/dayN.html
   ```
   It prints the subject line. Check the look once with headless chrome
   (`google-chrome --headless=new --no-sandbox --window-size=420,1500 --screenshot=... file://...`).
4. Send with Gmail `send_message` to sahilshakoor@gmail.com: `subject` = the printed line,
   `htmlBody` = `sha256:<sha256 of the html file>:/home/claude/mail/dayN.html`, plus a one-line plain `body`.

## Chat message + phone alert
Numbers only, 3–5 short lines: each market's value and P&L today (and vs its index), anything sold by the
news alarm, total in rupees. No lists of fixes. One phone alert with the same headline numbers.

## Log doc
Day blocks in the doc (container c1e43ce7-5f7d-4ed4-a79e-fc40c66875fe, node 2beff8c6-6267): keep them short too —
the P&L table first.
