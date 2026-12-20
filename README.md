# FundForge — an autonomous, risk-first AI stock trading system

FundForge watches stock markets (India NSE, US, Hong Kong/China) around the clock. It reads
the news, scores every stock with a machine-learning model, avoids stocks that look
manipulated, and decides by itself what to buy, hold and sell. Hard risk limits sit on top
of all of that, and no model can override them.

> **Read this first.** No system can promise profits. In public tests where AI models
> traded real money by themselves, most of them lost it. Over 90% of Indian retail F&O
> traders lose money. FundForge is built to *find out honestly* whether it has an edge,
> starting with fake money, and to lose as little as possible while it finds out.
> It ships in **paper mode** and will refuse to trade real money until its own paper
> track record clears a gate you control. Nothing here is financial advice.

---

## 1. How it decides

```
                 ┌──────────── every hour, 24/7 ────────────┐
 Google News RSS │  headlines ─► FinBERT / lexicon sentiment │
 Yahoo RSS       │            └► promo/"pump" language score │──► news features
 GDELT (65 lang) └───────────────────────────────────────────┘
                                                                   │
 Daily prices (yfinance) ─► 30 factor features (momentum, trend,   │
                            volatility, volume, liquidity) ────────┤
                                                                   ▼
                     LightGBM cross-sectional RANKER (walk-forward, purged)
                                       │  "which stocks beat the others next month?"
                                       ▼
 Manipulation surveillance ──► ban list     Market regime filter ──► how much to invest
 (volume spike × run-up, promo headlines,   (200-day trend × volatility, with hysteresis)
  copy-paste coordination, silent moves,
  circuit streaks, post-dump collapse)
                                       ▼
                 Portfolio builder: top-k, hold buffer, inverse-vol weights, caps
                                       ▼
                 (optional) LLM analyst reads headlines — can VETO a new buy, never add one
                                       ▼
                 RISK MANAGER — final say: exclusions, no shorts, position/cash limits,
                 price sanity, stale-data guard, daily-loss halt, drawdown kill switch
                                       ▼
                 Broker: Paper (default) · Alpaca (US) · OpenAlgo (30+ Indian brokers)
                                       ▼
                 SQLite journal + HTML dashboard + Telegram alerts
```

### What it borrows from existing open-source projects (and what it avoids)

| Project | Idea taken | Why |
|---|---|---|
| **Microsoft Qlib** | LightGBM on a factor library, ranking stocks *against each other* | The most proven ML approach on public data. Market-wide moves cancel out. |
| **TradingAgents** (Tauric Research) | Separate analyst roles and a dedicated risk team with the final say | Debate-style reasoning is useful, but the risk layer must be deterministic. |
| **virattt/ai-hedge-fund** | Paper first; live disabled by default and opt-in | Real money only after evidence. |
| **OpenAlgo** (Marketcalls) | One API for 30+ Indian brokers, self-hosted | No vendor lock-in; handles the daily broker login. |
| **FinBERT** (Prosus) | Finance-tuned sentiment model | Generic sentiment misreads finance text. |
| **Pump-and-dump research, SEBI finfluencer cases** | Fuse price/volume anomalies with promotional/coordinated media | Manipulation now starts on social media; volume alone misses it. |
| **López de Prado / Bailey** | Purged walk-forward training, Deflated Sharpe Ratio | Guards against the #1 failure: a backtest that only worked by luck. |
| **Alpha Arena & StockBench results** | LLMs never make the final call; low turnover by design | The LLM traders that lost the most over-traded. |
| **Bot post-mortems** (dev.to and others) | Idempotent orders, pre-trade position checks, kill switch, paper period | The most common real losses came from execution bugs, not from the model. |

---

## 2. Quick start (10 minutes, no accounts needed)

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q                  # 16 safety tests
python -m fundforge demo             # offline: synthetic markets, backtest + 60-day paper replay
```
Open `reports/demo_backtest.html` and `reports/demo_dashboard.html` in a browser.
The demo uses **simulated** markets with planted pump-and-dump events, so you can see every
part working. Its returns mean nothing about real markets.

---

## 3. Roadmap from zero to (maybe) real money

| Phase | What you do | Exit criteria |
|---|---|---|
| **0. Demo** | `python -m fundforge demo` | You understand the dashboard. |
| **1. Real-data backtest** | `python -m fundforge backtest --trials N` (N = how many configs you've tried) | Deflated Sharpe ≥ 0.95 **and** beats the benchmark after costs. If not, stop here. That result is a success: it saved you money. |
| **2. Paper trading ≥ 3 months** | `mode: paper`, run 24/7. For the US, connect an **Alpaca paper** account (free) for realistic fills. | `python -m fundforge live-check` passes: ≥ 60 days, ≥ 10 rebalances, beat benchmark, drawdown < 15%. |
| **3. Small live** | Fund an amount you can afford to lose entirely. Set `mode: live` and `FUNDFORGE_LIVE=I_ACCEPT_THE_RISK`. | Live results track paper results for 3 more months. |
| **4. Scale slowly** | Add capital in steps, only from profits. | Never let one sleeve exceed what you'd accept losing. |

---

## 4. Running 24/7

**India (NSE) live orders need a static IP.** Since 1 April 2026, brokers reject API orders
that don't come from the IP you registered with them. A home connection usually has a
changing IP, so use a small Linux VPS with a reserved static IPv4, ideally in Mumbai. Then:

```bash
git clone <your copy> /opt/fundforge && cd /opt/fundforge
cp .env.example .env && nano .env
docker compose -f deploy/docker-compose.yml up -d --build     # restarts itself after crashes/reboots
```
Alternatives: `deploy/fundforge.service` (systemd, no Docker) or `deploy/windows_start.bat`
(fine for paper trading on your PC. A sleeping laptop misses trades).

What runs when (all automatic):
- **news**: every hour, all day, every day (background thread)
- **rebalance**: at each market's `rebalance_time`, every 5 trading days
- **daily**: 20 minutes after each close. Marks to market, runs risk guards, scans for manipulation, refreshes the dashboard.
- **retrain**: Saturdays

Indian brokers need a fresh login every trading morning. OpenAlgo gives you a web page for that.
FundForge alerts you on Telegram if a job fails because the session expired.

---

## 5. Rules that apply to you (India) — read before going live

- **SEBI retail algo framework (mandatory since 1 April 2026):** static IP registered per API
  key, under 10 orders/second (FundForge throttles to 8), and your broker will ask for an
  undertaking that you wrote the algorithm yourself. NSE tightened who may use static-IP API access
  in November 2026. Ask your broker whether you qualify as a "tech-savvy retail investor" running your own code.
- **Insider trading:** your employer's group companies are on `risk.exclusions`, because SEBI's
  insider-trading rules and your company's code of conduct apply to you. **Add any listed supplier, customer or
  partner you have non-public information about.** In procurement that can include vendors.
  Check your company's code of conduct with the compliance team before running any automated trading.
- **US stocks (LRS):** up to USD 250,000 a year. TCS of 20% applies to remittances above ₹10 lakh
  in a financial year (it's credited against your tax, but it locks up cash). RBI does not allow
  remitting money for margin, so FundForge stays long-only and unleveraged.
- **China:** Indian residents can't open mainland accounts. The usual routes are Hong Kong-listed
  H-shares (HK sleeve, needs an LRS broker that trades HKEX), US-listed ADRs and ETFs.
- **Tax:** delivery trades held ≤ 12 months → STCG at 20%. Held longer → LTCG 12.5% above ₹1.25 lakh.
  Intraday = speculative business income at slab rates. FundForge only places delivery (CNC) orders.
  Talk to a CA about US-stock taxation and Schedule FA reporting.

---

## 6. Commands

```
python -m fundforge demo | backtest [-m NSE] [--trials 5]
python -m fundforge run                 # 24/7 engine
python -m fundforge once                # run due jobs once (cron-style)
python -m fundforge rebalance -m NSE [--flatten]
python -m fundforge daily [-m NSE]      # close-of-day job + end-of-day summary
python -m fundforge summary [--format text|html|json]
python -m fundforge news | status | report | live-check
python -m fundforge kill [-m NSE]       # emergency: stop all buying
python -m fundforge resume [-m NSE]
```

### Daily reports
After each market closes, FundForge sends an end-of-day summary: equity, day and total P&L vs the index,
positions, trades, blocked orders, manipulation flags and risk status. It goes to Telegram if
`TELEGRAM_BOT_TOKEN` is set, and to email if the `SMTP_*` settings in `.env` are filled (Gmail needs an App Password).

### Small accounts
With a few thousand rupees, flat per-sale charges (DP charges) are a real percentage of each trade.
`min_position_value` makes small accounts hold fewer, larger positions, and `flat_fee_per_sell`
puts that charge into backtests and paper trading. `config/paper_3day.yaml` is a ready ₹10,000 / $200 setup.

## 7. Safety features (all tested in `tests/test_core.py`)

- Paper mode default. Live needs `mode: live` + env phrase + passing the live gate.
- Kill switch at 15% drawdown per market, which needs you to resume. Daily 3% loss halt.
- Selling is always allowed, buying is blocked when any guard trips.
- Exclusion list, no shorting, no leverage, 5% cash buffer, 15% position cap, 20% order cap.
- Price-sanity check (rejects orders >6% from last close). During development it caught a data bug.
- Stale-data guard (no buying on prices older than 4 days).
- Idempotent orders (the same order is never sent twice in a day), throttled to 8/sec.
- Every decision, order, rejection, veto, flag and alert is journaled in SQLite.
- No-look-ahead tests on features and surveillance. Purged training test.

## 8. Known limitations — be honest with yourself

- **Survivorship bias:** the starter universes are *today's* large caps. A backtest over past
  years therefore favours stocks that went on to succeed, so expect real results to be worse than the backtest.
- **yfinance** is free and unofficial. It can rate-limit or break. For serious use, switch to a
  paid feed or broker data (Kite Connect's paid plan includes historical data).
- **News history:** free sources only give recent headlines, so news features start contributing after
  you have collected a few months of history. Backtests on real data effectively test prices only.
- Ticker lists drift (mergers, renames). Missing tickers are skipped automatically.
- OpenAlgo endpoint names follow its v1 REST API. Verify them against your installed version before going live.
- Alpaca *live* accounts for Indian residents are limited. Its paper accounts are open to everyone.
  Interactive Brokers is a common live alternative, but no adapter is included yet.
- HK board-lot sizes differ per stock. The config uses a placeholder.
