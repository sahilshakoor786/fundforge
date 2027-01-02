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
   Add `--note "..."` (repeatable) for the few lines he must know: a correction, "Hong Kong's gain could not be made
   for real at this size", the IPO desk result. Side tests are left out unless `--tests` is given.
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

## For the Day 2 report (Tue 22 Dec) - say these plainly, once
- Day 1 figures were corrected: the bot had valued closes with half-day or old prices. Real 21 Dec closes:
  NSE 9,970.67 (-29.33), HK 9,980.26 (-19.74, was reported +0.26), US 199.90 (-0.10). Use
  reports/ledger_fix.txt and the equity record, never the numbers in the Day 1 email.
- HK paper profit is not a real-life result: the lots it holds (100-400 shares) can't be bought for real
  (most of these trade in lots of 500-2,000) and the usual broker minimum is HK$18 an order.
- US holds the S&P 500 fund from Tue 22 Dec 20:30 IST. India keeps its stocks until 6 Jan 2027, then a mix of
  3 funds (NIFTY 50, Next 50, gold). HK keeps its stocks until 7 Jan, then the Hang Seng fund 3115.HK (one lot
  = ~HK$8,000, fits the account; 2800.HK did not). Reason: reports/reality_lab.txt and reports/fund_lab.txt.
- Stock picking continues as no-money side tests (in each card) and in the separate news trader.

## IPO desk (paper, own Rs 15,000) - in every report from Tue 22 Dec
- Read reports/ipo_desk.txt (cron, weekdays 16:05 IST). Put it right after the country table: profit so far,
  then "closing today: APPLY / SKIP <name>". Small investors can usually still apply until 5 pm.
- Rule: big funds bid 10x or more AND 3x as hard as small investors. Tested in reports/ipo_lab.txt: 264 IPOs,
  Sep 2024-Dec 2026. Picked on 2024-25, checked on 2026: about Rs 283 an application (t 3.4), Rs 194 without the
  3 best. On Rs 15,000: 2025 avg +7,869, 2026 avg +8,868 (before tax), 1 in 33 years a loss in the replay.
- Always say: paper only; needs Rs 15,000 (one lot), not 10,000; he must apply himself in his own broker/UPI app,
  one application per PAN; the test covers a strong IPO market only (no bad market in it); not advice.
- Never add JSW group IPOs. The IPO site asked for fewer visits: never run a big download from it again.
- 117 timing rules in 22 countries (reports/world_lab.txt): none passed on 2013-2026.

## Why a market lost or gained (from Wed 23 Dec)
- Each JSON now has `why`: what the shares did, what fees and trading cost, and what the same money would have made
  in the index. The email shows it as one line per country; in chat, say it in one short line per market.
- `reports/why.txt` has it stock by stock. `reports/loss_lab.txt`: how often funds show a loss by holding time.
- Correction to keep straight: waiting until 6 Jan for India's switch does NOT save fees (about Rs 93 on any day).
- IPO desk: if the site refuses the server, search the web at ~4:10 pm for each main-board IPO closing that day, put QIB
  and retail demand, the time seen and the source in config/ipo_seen.json, commit before 5 pm. After listing add odds,
  open and issue there too.

## Real money (prepared 22 Dec, NOT started)
- fundforge/real.py: plans, checks and slips only. In live mode every order goes through AskFirst: it is written as a
  slip and never sent. There is no switch to skip that. Claude never moves money, logs in or presses buy.
- reports/real_plan.txt: the two purchase steps, the exact transfer amounts and yearly charges by broker.
- Order of steps: small test (one unit of each fund, then Rs 100 sent back to the bank), then the rest; IPO only after 10
  paper applications. US real money not before about Rs 1 lakh (a Rs 10,000 transfer costs ~11%). Hong Kong: not for real.
- IPO desk looks twice: 14:40 (could be done for real; brokers want it before 3 pm) and 16:05 (APPLY then is marked LATE).
- Personal amounts go only in his private money-book Sheet, never in this public repo or on the server's web page.

## Mistakes check (from Wed 23 Dec)
- reports/mistakes.txt (made after every update): each of the six pots against the index, split into idle money, costs, picks.
- 21-23 Dec: Rs 4,891 behind the index in total = idle money 4,563 (93%), costs 387, picks +59 (nothing).
- News trader from 24 Dec: records only (its rule failed on 418,062 headlines); its idle money waits in the index fund.
  It sold its 4 US shares by the 3-day rule on Wed 23 Dec near the US close. Say "index fund", not "news trades", in reports.

## Automatic real buying (decided Wed 23 Dec evening)
- He wants it fully automatic. Broker API orders need a registered fixed IP, and since NSE's 20 Nov 2026 notice that is only for
  people who develop their own algo with programming knowledge; they sign to that. This code was written with an AI, so he must ask the
  broker first and never sign something untrue. Until a clear yes: no API orders.
- Route open to everyone: Zerodha Kite stock SIP, amount split equally over the same 3 funds, monthly, UPI autopay. No API needed.
- Claude never places, approves or sets up a real order or payment, and never holds his keys.

## 23 Dec, late evening: India dropped, foreign markets only (US, Hong Kong, others)
- India pretend pot frozen from 24 Dec: keeps its shares, no new orders (a fraud alarm may still sell). News pot India off.
  The IPO desk keeps recording on paper (only rule that passed its test); real IPOs would need an Indian account.
- Platform research (17 web look-ups): Interactive Brokers is the only broker found that takes people living in India directly, trades
  US + Hong Kong + Japan + Singapore + Europe, and lets an individual's program send orders. Weekly manual login with 2FA; no headless
  login supported. HK minimum HK$18 an order; US about $1 (1% on tiny fractional orders). Cash account only, no margin.
  Alpaca: US only for individuals (its Hong Kong/Europe shares are for partner firms); accepts India per brokerchooser, not confirmed
  by Alpaca. Zerodha/INDmoney/Vested/Groww US investing: no way found for an individual's bot. moomoo/Tiger/Longbridge/Saxo: found no
  proof that they accept residents of India.
- Forex and margin are not allowed under RBI's LRS. Claude places no real orders; the bot may, once he connects and switches it on.

## 23 Dec, 21:45: he can start with only Rs 10,000
- Hong Kong is out at that size (one block of the index fund ~Rs 97,000). US first. Sending Rs 10,000 abroad costs ~Rs 700-1,350
  (7-13%), Rs 1 lakh ~Rs 1,300-2,600 (1.3-2.6%). India-listed foreign ETFs trade 11-99% above their value (2 Dec): do not use.
- fundforge/us_pot.py (was foreign.py): US pot at Alpaca, practice account only, run by the bot alone (cron hourly in the US session), acts as if it had
  Rs 10,000 minus bank charges (~$93). He types the practice keys himself on the server: `fundforge-keys`. Result: reports/foreign.txt.
- Real switch for Alpaca is a later, separate step (needs Alpaca's yes to a resident of India, and his own hand).

## 23 Dec, 22:03: "let it trade with real money, I don't care about the risks"
- Real-money switch for the US pot is built: he types `fundforge-real on` on the server (real keys, dollar limit twice, REAL MONEY).
  `fundforge-real off` stops it, `fundforge-real status` shows the last lines. Claude never types these for him.
- It needs 5 clean practice days first (was 60; same file runs practice and real). Buys SPY only, never sells, never above the limit,
  one order a day, switches itself OFF on any problem. Runs a fixed copy in /opt/fundforge-real as user ffreal.
- When it is on, automatic code updates on the server stop (/etc/fundforge/updates.off): he types `fundforge-update` himself.
- Never put real amounts in reports/ (public page). The main engine's own 60-day lock is unchanged.
- Interactive Brokers (Hong Kong and others): whole shares only by API (error 10243), so not before about Rs 1 lakh. Not built.
- India: exchange rule on bots written by someone else. Not to be worked around.

## 23 Dec, 22:12: "make it trade in India and other countries as well"
- India pot switched on again on paper (fund switch on 6 Jan, idle cash into the funds, news money parked). All three markets run.
- Real money in India: automatic buying through Zerodha's own SIP (Orders > SIP, by amount, UPI autopay), the 3 funds of the India plan.
  The bot itself may place orders there only if Zerodha confirms in writing that he qualifies for the static-IP route, knowing that an AI
  wrote the code. No untrue undertaking.
- Hong Kong and others: one Interactive Brokers account, about Rs 1 lakh for one block of the fund.

## 23 Dec, 22:23: "I will take confirmation from them, you just prepare"
- India pot at Zerodha is prepared: fundforge/zerodha_pot.py + `fundforge-zerodha practice | on | login | off | status` (he types them).
  Buys the 3 India funds only, limit orders, one round a day, first round one unit each, never sells, never above his rupee limit,
  switches itself OFF on a refused order. Uses Zerodha's free plan (no prices there, so prices come from Yahoo).
- `on` asks first whether Zerodha has said yes IN WRITING, knowing that an AI wrote the code. Needs 3 clean check days
  (reports/zerodha_check.txt, no account, no orders). He logs in only on days it should buy (their login ends at 6 in the morning).
- Tested only against a pretend Zerodha so far. `practice` runs it on Zerodha's own practice server; he does that login himself.

## 23 Dec, 22:36: "I want the bot selling and buying quick as it analyses the pattern in real time"
- fundforge/quick.py: quick trader, PRETEND MONEY ONLY (no broker in the file). Looks every minute, acts on finished 5-minute bars, one share
  at a time, sells everything before the close. US pot $100 (6 shares), India pot Rs 10,000 (6 shares). Report: reports/quick.txt.
- reports/quick_lab.txt: nine quick rules on past prices after costs (hourly ~2-3 years, 5-minute 60 days); the best 5-minute rule trades live.
- It may only go to real money after it beats simply holding the fund, after costs, on days it has not seen (luck test 2 or more).
- US day-trade limit ($25,000 rule) ended 4 June 2026. In India live prices for bots cost Rs 500 a month at Zerodha.

## 23 Dec, 22:47: "do some research and improve it, will it work on zerodha?"
- Published evidence: plain opening breakouts fail after costs in India (Nifty 100, 2021-25: gross Rs 173, costs Rs 2,357) and on newer US data;
  choosing the BUSIEST shares of the day is what made the US paper's result. Night-only holding of the S&P 500 fund loses its edge to costs.
- quick.py now runs that second method next to the first: after 5 minutes it finds the shares trading 1.5x+ their usual volume and rising, up to
  three at a time, with a stop. Tested in reports/quick_lab.txt (v2; ~80 US and ~65 Indian shares, 60 days), live in reports/quick.txt.
- India day trades now end at 15:09: since 3 Aug 2026 the big shares stop normal trading at 15:15 and Zerodha closes day trades at 15:12 (Rs 59 each).
- On Zerodha quick trading would need: their written yes, a login every trading morning, live prices (Rs 500 a month on their paid plan), and
  0.03% brokerage + taxes on every trade. zerodha_pot.py does the fund plan only.

## 23 Dec, 23:17: "it should do like a lot, like high frequency trading"
- Third quick method, pretend money: may buy or sell every minute on 1-minute prices (4 US, 4 Indian shares). Test: reports/quick_fast.txt.
- Real high-frequency trading is not possible from this server: free prices come seconds late, one look a minute, retail fees per trade.
- Never offer the every-minute method for real money unless it earns after costs in the live test.

## 23 Dec, 23:29: "search the entire web, read papers, videos, other people's repos, run the hypotheses, then make conclusions"
Read: 3 arXiv papers on AI trading (one only up to 100,000 of 114,600 characters), abstracts/summaries of about ten others, 11 GitHub
projects, 5 video transcripts. Tests: reports/why_lab.txt and reports/why_check.txt (200 Indian and 613 US shares, 11 years).
- Main reason for losses: the pattern in a short trade is smaller than its cost. India, newer half, extra per trade: 1 day -0.06%, 3 months +3.0%;
  cost of one buy and sale with Rs 10,000 split in three: 0.78%.
- Luck: 41% (India) / 45% (US) of coin-flip bots are in profit after 3 days, 5% / 19% after a year; the fund: 56% / 58% and 82%.
- Quick profits win often and earn little: sell at +3% won 75%, made +0.39% a trade; hold a month won 55%, made +1.35% (India, before costs).
- S&P 500 fund since 1993: +10.5% a year held, +0.4% a year only by day. (India's opening prices for the fund look wrong: do not quote its split.)
- Lead 1 rejected: India, 3%+ falls at the open: +147% over 11 years after costs, but +86% of it in 2020, -19% in 2026, nothing on 5-minute prices.
- Lead 2 kept as a side test: India, 10 strongest of 3 months, held a month: +0.85% a month before costs, 9 of 11 years, luck 2.3; today's list
  flatters it and Rs 10,000 is too small for it.
- Monthly switching (Nifty/gold/cash): 10.4-14.0% a year by setting, against 11.9% for the 3-fund mix: no change.
Decision: real money stays with the fund plan; the quick traders stay on pretend money.

## 24 Dec, 07:50: corrections found while writing the full export
- The India plan holds THREE funds (NIFTY 50, Next 50, gold). Its tested result is 13.1% a year, worst fall -22.0% (reports/fund_lab.txt, "mix without MON100"),
  against 12.7% for the index. The 15.8% figure is for a four-fund mix with the Nasdaq fund and must not be quoted for the plan.
- India momentum side test shows -9.2% since 22 Dec only because of a missed Bosch split: do not quote it.
- News pot US, 23 Dec close: $200.17. It sold Walmart, Nvidia and Goldman; Broadcom was bought in the afternoon and is still held.

## 24 Dec, evening: daily report goes on, and a clock mistake
- Sahil expects a report EVERY trading day, also after the 3-day run. Send it ~16:25 India time, Mon-Fri when NSE is open (closed 25 Dec).
  The final 3-day report never went out: its timer had been switched off by the app on 23 Dec, and nobody noticed. Check that the next one is set.
- Always include the quick traders (reports/quick.txt) as a note; they are not in the email's total.
- The server clock is India time, but four timed lines in deploy/server_hook.sh still had UTC hours. So the IPO desk looked at 9:10 and 10:35 am
  instead of 2:40 and 4:05 pm (its two SKIPs of 24 Dec do not count, now "MISSED"), the Zerodha check never ran in market hours, and the switched-on
  real pots would have looked at the wrong hours. Fixed, with a test (test_server_timetable_is_in_india_time).
- Zerodha check days start again: 28, 29, 30 Dec at the earliest.
- News pot: its closing value now waits 20 minutes for the final price. On 24 Dec the India news pot was 9,932.18, not 9,942.41.

## 27 Dec: "Xerox went up, you should have told me"
- True: the bot only followed 52 large US companies (price over $5, $50 million traded a day). Xerox (XRX) was not among them.
  16 Dec $0.55 -> 24 Dec $1.31 (2.4 times, not 5). It stood at $3.42 on 18 Sep.
- New: fundforge/movers.py, watch only. After each close it looks at the most traded and fastest rising shares of the whole US and Indian market.
  reports/movers.txt lists the take-offs and what buying at the listed close would have made since. reports/movers_test.txt: 11 years of such cases.
- In every daily report: one line per market with the 2-3 biggest movers (name, from, to, days), and how the older listed ones did. Say "not a tip".

## 28 Dec: half days, and a needless sale
- US markets closed at 1 pm New York time on 24 Dec (11:30 pm in India). The bot did not know: two US quick pots kept an S&P 500 fund over the
  weekend, and the news pot "sold" Broadcom hours after the close. Fixed: markets.Market.close_on(day), quick.close_today. Next half day: Hong Kong, 31 Dec, noon.
- Hong Kong news pot: sold its fund to pay for SMIC (0981.HK, -15% in 5 days, panic-dip rule), whose smallest block was too dear, then bought the fund
  back: HK$22 lost. Fixed: it checks the block price first.
- News pot closing values now use the official closing price. Hong Kong on 24 Dec was 10,214.13, not 10,244.13 (corrected by the ledger check).
- Do not push code while a market that holds quick positions is open unless needed: every push restarts the traders.

## 29 Dec: Hong Kong closes were read too early
- At 16:20 Hong Kong time the final (auction) prices are not in the free data yet: 24 Dec was HK$30 too high, 28 Dec HK$23 too low (right: 10,214.13
  and 10,198.13). Now read 50 minutes after the close (about 14:20 India time), for the main bot and the news pot.
- US quick pots sold the fund they had kept over the half day on 28 Dec at the open. The news pot skipped SMIC without selling its fund.

## 30 Dec: India's holidays for 2027
- The calendar package ends for India on 31 Dec 2026, so every weekday of 2027 looked like a trading day (first wrong one: 26 Jan). The 10 weekday
  closures from NSE circular CMTR78111 are now in fundforge/markets.py (NSE_CLOSED). NSE is open on 1 Jan 2027; the US and Hong Kong are closed.
- Hong Kong's close on 29 Dec (10,291.13) stayed the same the next day: the later reading time works.
- Zerodha check: 3 of 3 clean days. The connection stays locked until Zerodha's written yes.

## 3 Jan 2027: money caps lifted on the pretend-money bot (Sahil's request)
- One share: up to 100% of a pot (was 15%; NSE 36%, US/HK 97%). Invested: up to 99% (1% left for fees; was 95%).
- Daily pause after a 3% loss: off. Stop buying after a 15% fall: off. Orders a day: 1,000 (was 30). One order: up to 100% (was 20%).
- Not changed: price and stale-data checks (they stop trades on broken prices), JSW exclusions, manipulation filter, no shorting
  (no strategy bets on falls), real-money gates (Sahil switches real money on himself; Zerodha waits for their written yes).
