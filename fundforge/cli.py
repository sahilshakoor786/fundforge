"""Command line.

  python -m fundforge demo                 offline demo on synthetic markets (no internet, no keys)
  python -m fundforge backtest             walk-forward backtest on real data (needs internet)
  python -m fundforge run                  start the 24/7 engine
  python -m fundforge once                 run whatever jobs are due right now, then exit (for cron)
  python -m fundforge rebalance -m NSE     force a rebalance now
  python -m fundforge news                 fetch & score news now
  python -m fundforge status               positions, equity, switches
  python -m fundforge report               regenerate the HTML dashboard
  python -m fundforge kill / resume        emergency stop / restart buying
  python -m fundforge live-check           is the system allowed to go live yet?
"""
from __future__ import annotations

import argparse
import logging
import logging.handlers
import sys
from pathlib import Path

import pandas as pd

from .config import Config


def setup_logging(cfg: Config, verbose: bool = False) -> None:
    log_dir = cfg.resolve(cfg.get("log_dir", "logs"))
    log_dir.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    root = logging.getLogger()
    root.setLevel(logging.DEBUG if verbose else logging.INFO)
    fh = logging.handlers.RotatingFileHandler(log_dir / "fundforge.log", maxBytes=5_000_000, backupCount=5,
                                              encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    root.handlers[:] = [fh, sh]
    for noisy in ("urllib3", "yfinance", "peewee", "matplotlib"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def cmd_backtest(cfg: Config, args) -> None:
    from .backtest.engine import run_backtest
    from .backtest.metrics import fmt_stats
    from .pipeline import Pipeline
    from .report import backtest_report

    pipe = Pipeline(cfg)
    markets = [args.market] if args.market else cfg.enabled_markets()
    results = []
    for m in markets:
        print(f"\n=== {m}: building data & features ...")
        st = pipe.build(m)
        print(f"{len(st.names)} stocks, {len(st.dates)} days. Walk-forward training (takes a few minutes) ...")
        res = run_backtest(st, cfg, n_trials=args.trials)
        results.append(res)
        print(fmt_stats(res.stats))
        print(f"  mean daily IC        {res.ic.mean():>10.3f}")
    out = backtest_report(results, cfg.resolve("reports/backtest.html"),
                          note=f"Deflated Sharpe assumes you tried {args.trials} configuration(s). "
                               "Every setting you change and re-test counts as another trial.")
    print(f"\nReport: {out}")


def cmd_demo(cfg: Config, args) -> None:
    """Everything offline: synthetic markets, synthetic news, backtest, then a
    replay of the last ~3 months through the real engine in paper mode."""
    from .backtest.engine import run_backtest
    from .backtest.metrics import fmt_stats
    from .data.news import synthetic_news
    from .data.prices import ReplayProvider, SyntheticProvider
    from .engine import Engine
    from .pipeline import Pipeline
    from .report import backtest_report, live_report
    from .storage import Store

    cfg.set("data.provider", "synthetic")
    cfg.set("alerts.telegram", False)
    cfg.set("news.enabled", False)
    db = cfg.resolve("data/demo.db")
    for suffix in ("", "-wal", "-shm"):
        Path(str(db) + suffix).unlink(missing_ok=True)
    for p in cfg.resolve("data/models").glob("*.pkl") if cfg.resolve("data/models").exists() else []:
        p.unlink()
    markets = [m for m in ("NSE", "US") if cfg.get(f"markets.{m}.enabled")]
    base = SyntheticProvider(seed=int(cfg.get("data.synthetic_seed", 7)), years=int(cfg.get("data.history_years", 6)))
    pipe = Pipeline(cfg, provider=base)
    news = {}
    results = []
    for m in markets:
        names, panel, bench, hist = pipe.load_prices(m)
        news[m] = synthetic_news(hist, names, m, events=base.events, informativeness=0.3)
        pipe.news_override = news
        print(f"\n=== {m}: synthetic market, {len(names)} stocks, planted pump-and-dumps: "
              + ", ".join(f"{e['ticker']}@{e['start'].date()}" for e in base.events))
        st = pipe.build(m)
        res = run_backtest(st, cfg, n_trials=args.trials)
        results.append(res)
        print(fmt_stats(res.stats))
        caught = {b[1] for b in res.banned_log if b[1] != "KILL"}
        print(f"  surveillance banned: {sorted(caught)}")
    bt = backtest_report(results, cfg.resolve("reports/demo_backtest.html"),
                         note="<b>SYNTHETIC DATA.</b> These markets are simulated so the system can be "
                              "demonstrated offline. The numbers say nothing about real-market performance.")
    print(f"\nBacktest report: {bt}")

    # ---- replay the last N trading days through the live engine (paper mode)
    days = args.days
    store = Store(db)
    cfg.set("mode", "paper")
    eng = Engine(cfg, store=store, provider=base, news_override=news)
    all_dates = pipe.build(markets[0]).dates[-days:]
    print(f"\nReplaying {days} trading days through the live engine in PAPER mode ...")
    for i, d in enumerate(all_dates):
        eng.sim_date = d.date()
        eng.pipe.provider = ReplayProvider(base, d.date())
        eng.pipe.news_override = {m: n[pd.to_datetime(n["published"]) <= d.tz_localize("UTC") + pd.Timedelta(hours=23)]
                                  for m, n in news.items()}
        for m in markets:
            eng._states.pop(m, None)
            if i % int(cfg.get("strategy.rebalance_every_days", 5)) == 0:
                eng.job_rebalance(m)
            eng.job_daily(m)
    out = live_report(store, cfg, cfg.resolve("reports/demo_dashboard.html"))
    for m in markets:
        e = store.equity_curve(m)
        print(f"  {m}: paper equity {e['equity'].iloc[0]:,.0f} -> {e['equity'].iloc[-1]:,.0f}  "
              f"({e['equity'].iloc[-1] / e['equity'].iloc[0] - 1:+.1%})")
    ok, gate = eng.live_gate()
    print("\nLive gate (would live trading be allowed?):\n" + gate + f"\n=> {'PASS' if ok else 'NOT YET'}")
    print(f"Dashboard: {out}")


def cmd_status(cfg: Config, args) -> None:
    from .storage import Store

    store = Store(cfg.resolve(cfg.get("db_path")))
    print(f"mode: {cfg.get('mode')}   global kill switch: {store.kv_get('kill_switch', False)}"
          f"   heartbeat: {store.kv_get('heartbeat', 'never')}")
    for m in cfg.enabled_markets():
        e = store.equity_curve(m)
        last = f"{e['equity'].iloc[-1]:,.2f}" if not e.empty else "n/a"
        print(f"\n[{m}] equity {last}  cash {store.get_cash(m)}  kill={store.kv_get(f'kill:{m}', False)}"
              f"  last rebalance={store.kv_get(f'last_rebalance:{m}', 'never')}")
        for t, (q, p) in store.get_positions(m).items():
            print(f"   {t:<16} {q:>10g} @ {p:,.2f}")
    al = store.query_df("SELECT ts, level, market, message FROM alerts ORDER BY id DESC LIMIT 5")
    if not al.empty:
        print("\nrecent alerts:\n" + al.to_string(index=False))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="fundforge", description="Autonomous AI stock trading system")
    ap.add_argument("-c", "--config", default=None, help="path to settings.yaml")
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("demo"); p.add_argument("--days", type=int, default=60); p.add_argument("--trials", type=int, default=1)
    p = sub.add_parser("backtest"); p.add_argument("-m", "--market"); p.add_argument("--trials", type=int, default=1)
    p = sub.add_parser("run"); p.add_argument("--poll", type=int, default=30)
    sub.add_parser("once")
    p = sub.add_parser("rebalance"); p.add_argument("-m", "--market", required=True)
    p.add_argument("--flatten", action="store_true", help="sell everything in this market")
    sub.add_parser("news")
    p = sub.add_parser("daily", help="close-of-day job: mark to market, risk, flags, summary")
    p.add_argument("-m", "--market")
    p = sub.add_parser("summary"); p.add_argument("-m", "--market")
    p.add_argument("--format", choices=["text", "html", "json"], default="text")
    sub.add_parser("status")
    sub.add_parser("report")
    p = sub.add_parser("kill"); p.add_argument("-m", "--market")
    p = sub.add_parser("resume"); p.add_argument("-m", "--market")
    sub.add_parser("live-check")
    p = sub.add_parser("event-study", help="test whether news events moved prices (needs internet)")
    p.add_argument("--start", default="2023-01-01"); p.add_argument("--end", default=None)
    p.add_argument("--sources", default="bse,sec,dod"); p.add_argument("--refresh", action="store_true")
    p.add_argument("--out", default="reports/event_study.txt")
    sub.add_parser("event-run", help="paper-trade news events (separate service)")
    p = sub.add_parser("ab-test", help="test rule changes against the current bot on real history")
    p.add_argument("--out", default="reports/ab_test.txt")
    p = sub.add_parser("dip-study", help="does buying right after a panic drop pay? (needs internet)")
    p.add_argument("--out", default="reports/dip_study.txt")
    p = sub.add_parser("source-check", help="which news/opinion sources answer from this machine")
    p.add_argument("--out", default="reports/source_check.txt")
    p = sub.add_parser("model-lab", help="try versions of the ranking model on ~5 years of real prices")
    p.add_argument("--out", default="reports/model_lab.txt")
    p = sub.add_parser("universe-lab", help="does the model do better choosing from more stocks (NIFTY 200)?")
    p.add_argument("--out", default="reports/universe_lab.txt")
    p = sub.add_parser("lookahead-check", help="does any input peek at the future? (idea from freqtrade)")
    p.add_argument("--out", default="reports/lookahead_check.txt")
    p.add_argument("--dates", type=int, default=12)
    p = sub.add_parser("email-render", help="build the daily email (money first) from daily JSON files")
    p.add_argument("--main", nargs="*", default=[])
    p.add_argument("--news", nargs="*", default=[])
    p.add_argument("--title", default="")
    p.add_argument("--fx", default="", help='e.g. {"USD": 90.1, "HKD": 11.6}')
    p.add_argument("--log-url", default="")
    p.add_argument("--note", action="append", default=[], help="a short line under the money table (repeatable)")
    p.add_argument("--tests", action="store_true", help="also show the no-money side tests")
    p.add_argument("--out", default="reports/email.html")
    p = sub.add_parser("remark", help="correct the saved daily numbers with real closing prices")
    p.add_argument("--id", default="remark"); p.add_argument("--out", default="reports/ledger_fix.txt")
    p = sub.add_parser("reality-lab", help="what would this small account really have earned, after every fee?")
    p.add_argument("--out", default="reports/reality_lab.txt")
    p = sub.add_parser("fund-lab", help="does moving between a few broad funds beat holding the index fund?")
    p.add_argument("--out", default="reports/fund_lab.txt")
    p = sub.add_parser("world-lab", help="hunt for timing and switching patterns in 22 countries' markets")
    p.add_argument("--out", default="reports/world_lab.txt")
    p = sub.add_parser("movers", help="watch only: shares anywhere in the US and India that suddenly took off")
    p.add_argument("--out", default="reports/movers.txt")
    p = sub.add_parser("movers-test", help="does buying shares that just took off pay? 11 years of prices")
    p.add_argument("--out", default="reports/movers_test.txt")
    p = sub.add_parser("why-lab", help="why do traders and bots lose? eight questions put to real prices")
    p.add_argument("--out", default="reports/why_lab.txt")
    p = sub.add_parser("why-check", help="second look at the best leads of why-lab")
    p.add_argument("--out", default="reports/why_check.txt")
    p = sub.add_parser("ipo-lab", help="what is one small-investor IPO application worth, by rule?")
    p.add_argument("--out", default="reports/ipo_lab.txt"); p.add_argument("--since", type=int, default=2021)
    p = sub.add_parser("ipo-desk", help="paper: apply to today's closing IPOs when the tested rule says so")
    p.add_argument("--out", default="reports/ipo_desk.txt")
    p.add_argument("--early", action="store_true", help="the 2:40 pm look: say APPLY only if the rule already passes")
    p = sub.add_parser("loss-lab", help="how often the bot's own funds show a loss, by holding time")
    p.add_argument("--out", default="reports/loss_lab.txt")
    sub.add_parser("why", help="profit so far split into what the shares did and what trading cost, per trade")
    sub.add_parser("park-check", help="what the idle news money would buy now (places nothing)")
    p = sub.add_parser("mistakes", help="all pots: gap to the index split into idle money, costs and picks")
    p.add_argument("--usd", type=float, default=92.8); p.add_argument("--hkd", type=float, default=11.84)
    p = sub.add_parser("real-plan", help="what a real-money start would buy, cost and need as a transfer (places nothing)")
    p.add_argument("--budget", type=float, default=10000); p.add_argument("--out", default="reports/real_plan.txt")
    p = sub.add_parser("preview", help="what each market would buy now with the live settings (no orders)")
    p.add_argument("--out", default="reports/preview.txt")
    p = sub.add_parser("strategy-lab", help="fair head-to-head of stock pickers and risk controls")
    p.add_argument("--out", default="reports/strategy_lab.txt")
    p.add_argument("--years", type=int, default=11)
    p = sub.add_parser("luck-check", help="which parts of daily moves repeat and which are chance")
    p.add_argument("--out", default="reports/luck_check.txt")
    p.add_argument("--years", type=int, default=11)
    p = sub.add_parser("pattern-miner", help="search ~1,200 new rules on 2016-21, test the best on 2022-26")
    p.add_argument("--out", default="reports/pattern_miner.txt")
    p.add_argument("--years", type=int, default=11)
    p = sub.add_parser("pattern-lab", help="test patterns from published stock-market research on ~5 years")
    p.add_argument("--out", default="reports/pattern_lab.txt")
    p.add_argument("--years", type=int, default=11)
    p = sub.add_parser("news-model", help="learn how prices reacted to headlines, test on unseen days")
    p.add_argument("--months", type=int, default=3); p.add_argument("--no-collect", action="store_true")
    p.add_argument("--out", default="reports/news_model.txt")
    args = ap.parse_args(argv)

    cfg = Config.load(args.config)
    setup_logging(cfg, args.verbose)

    if args.cmd == "demo":
        return cmd_demo(cfg, args)
    if args.cmd == "backtest":
        return cmd_backtest(cfg, args)
    if args.cmd == "status":
        return cmd_status(cfg, args)
    if args.cmd == "ab-test":
        from .backtest.ab import cmd_ab_test
        return cmd_ab_test(cfg, args)
    if args.cmd == "dip-study":
        from .events.dip_study import cmd_dip_study
        return cmd_dip_study(cfg, args)
    if args.cmd == "source-check":
        from .events.source_check import cmd_source_check
        return cmd_source_check(cfg, args)
    if args.cmd == "model-lab":
        from .backtest.model_lab import cmd_model_lab
        return cmd_model_lab(cfg, args)
    if args.cmd == "universe-lab":
        from .backtest.model_lab import cmd_universe_lab
        return cmd_universe_lab(cfg, args)
    if args.cmd == "lookahead-check":
        from .backtest.bias_check import cmd_lookahead_check
        return cmd_lookahead_check(cfg, args)
    if args.cmd == "email-render":
        from .email_report import cmd_email_render
        return cmd_email_render(cfg, args)
    if args.cmd == "remark":
        from .remark import cmd_remark
        return cmd_remark(cfg, args)
    if args.cmd == "reality-lab":
        from .backtest.reality_lab import cmd_reality_lab
        return cmd_reality_lab(cfg, args)
    if args.cmd == "fund-lab":
        from .backtest.fund_lab import cmd_fund_lab
        return cmd_fund_lab(cfg, args)
    if args.cmd == "world-lab":
        from .backtest.world_lab import cmd_world_lab
        return cmd_world_lab(cfg, args)
    if args.cmd == "movers":
        from .movers import cmd_movers
        return cmd_movers(cfg, args)
    if args.cmd == "movers-test":
        from .movers import cmd_movers_test
        return cmd_movers_test(cfg, args)
    if args.cmd == "why-lab":
        from .backtest.why_lab import cmd_why_lab
        return cmd_why_lab(cfg, args)
    if args.cmd == "why-check":
        from .backtest.why_check import cmd_why_check
        return cmd_why_check(cfg, args)
    if args.cmd == "ipo-lab":
        from .backtest.ipo_lab import cmd_ipo_lab
        return cmd_ipo_lab(cfg, args)
    if args.cmd == "ipo-desk":
        from .ipo_desk import cmd_ipo_desk
        return cmd_ipo_desk(cfg, args)
    if args.cmd == "loss-lab":
        from .backtest.loss_lab import cmd_loss_lab
        return cmd_loss_lab(cfg, args)
    if args.cmd == "why":
        from .why import cmd_why
        return cmd_why(cfg, args)
    if args.cmd == "park-check":
        from .events.live import cmd_park_check
        return cmd_park_check(cfg, args)
    if args.cmd == "mistakes":
        from .mistakes import cmd_mistakes
        return cmd_mistakes(cfg, args)
    if args.cmd == "real-plan":
        from .real import cmd_real_plan
        return cmd_real_plan(cfg, args)
    if args.cmd == "preview":
        from .preview import cmd_preview
        return cmd_preview(cfg, args)
    if args.cmd == "strategy-lab":
        from .backtest.strategy_lab import cmd_strategy_lab
        return cmd_strategy_lab(cfg, args)
    if args.cmd == "luck-check":
        from .backtest.luck_check import cmd_luck_check
        return cmd_luck_check(cfg, args)
    if args.cmd == "pattern-miner":
        from .backtest.pattern_miner import cmd_pattern_miner
        return cmd_pattern_miner(cfg, args)
    if args.cmd == "pattern-lab":
        from .backtest.pattern_lab import cmd_pattern_lab
        return cmd_pattern_lab(cfg, args)
    if args.cmd == "news-model":
        from .events.news_model import cmd_news_model
        return cmd_news_model(cfg, args)
    if args.cmd == "event-run":
        from .events.live import cmd_event_run
        return cmd_event_run(cfg, args)
    if args.cmd == "event-study":
        from .events.run import cmd_event_study
        return cmd_event_study(cfg, args)

    from .engine import Engine

    eng = Engine(cfg)
    if args.cmd == "run":
        if cfg.get("mode") == "live":
            ok, why = eng.live_allowed()
            if not ok:
                sys.exit(f"Refusing to start in LIVE mode: {why}")
        eng.run_forever(args.poll)
    elif args.cmd == "once":
        print("ran:", eng.run_once())
    elif args.cmd == "rebalance":
        r = eng.job_rebalance(args.market, flatten=args.flatten)
        print(f"placed {len(r['placed'])}, rejected {len(r['rejected'])}, vetoed {len(r['vetoed'])}")
    elif args.cmd == "news":
        print("new headlines:", eng.job_news())
    elif args.cmd in ("daily", "summary"):
        from .daily_report import render_html, render_text, to_json
        markets = [args.market] if args.market else cfg.enabled_markets()
        sums = []
        for m in markets:
            if args.cmd == "daily":
                sums.append(eng.job_daily(m)["summary"])
            else:
                sums.append(eng.summary(m, eng._state(m)))
        fmt = getattr(args, "format", "text")
        print(to_json(sums) if fmt == "json" else render_html(sums) if fmt == "html" else render_text(sums))
    elif args.cmd == "report":
        eng.write_report()
        print(cfg.resolve(cfg.get("report_path")))
    elif args.cmd == "kill":
        eng.risk.trip_kill("manual kill from command line", args.market)
        print("kill switch ON — no new buys. Use `resume` to re-enable.")
    elif args.cmd == "resume":
        eng.risk.resume(args.market)
        print("resumed")
    elif args.cmd == "live-check":
        ok, rep = eng.live_gate()
        print(rep + f"\n=> {'PASS' if ok else 'NOT YET'}")


if __name__ == "__main__":
    main()
