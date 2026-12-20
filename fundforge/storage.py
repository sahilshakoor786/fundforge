"""SQLite journal: every decision, order, fill, alert and equity point is recorded.

If something goes wrong you can always answer "what did the bot do and why?".
"""
from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

SCHEMA = """
CREATE TABLE IF NOT EXISTS kv (
    key TEXT PRIMARY KEY, value TEXT, updated TEXT);
CREATE TABLE IF NOT EXISTS equity (
    ts TEXT, market TEXT, equity REAL, cash REAL, benchmark REAL, mode TEXT,
    PRIMARY KEY (ts, market));
CREATE TABLE IF NOT EXISTS positions (
    market TEXT, ticker TEXT, qty REAL, avg_price REAL, updated TEXT,
    PRIMARY KEY (market, ticker));
CREATE TABLE IF NOT EXISTS cash (
    market TEXT PRIMARY KEY, amount REAL, updated TEXT);
CREATE TABLE IF NOT EXISTS orders (
    id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, market TEXT, ticker TEXT,
    side TEXT, qty REAL, price REAL, status TEXT, broker_id TEXT, reason TEXT,
    mode TEXT, client_id TEXT UNIQUE);
CREATE TABLE IF NOT EXISTS signals (
    ts TEXT, market TEXT, ticker TEXT, ml REAL, sentiment REAL, manipulation REAL,
    combined REAL, target_weight REAL, flags TEXT,
    PRIMARY KEY (ts, market, ticker));
CREATE TABLE IF NOT EXISTS news (
    url TEXT PRIMARY KEY, ticker TEXT, market TEXT, title TEXT, source TEXT,
    published TEXT, sentiment REAL, promo REAL, fetched TEXT);
CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, level TEXT, market TEXT,
    message TEXT);
CREATE TABLE IF NOT EXISTS flags (
    ts TEXT, market TEXT, ticker TEXT, score REAL, reasons TEXT,
    PRIMARY KEY (ts, market, ticker));
CREATE TABLE IF NOT EXISTS model_runs (
    ts TEXT, market TEXT, rows INTEGER, ic_mean REAL, ic_ir REAL, notes TEXT);
"""


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Store:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(str(self.path), check_same_thread=False, timeout=30)
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.executescript(SCHEMA)
        self.conn.commit()

    # ---------------- generic ----------------
    def execute(self, sql: str, params: tuple | list = ()) -> sqlite3.Cursor:
        with self._lock:
            cur = self.conn.execute(sql, params)
            self.conn.commit()
            return cur

    def query_df(self, sql: str, params: tuple | list = ()) -> pd.DataFrame:
        with self._lock:
            return pd.read_sql_query(sql, self.conn, params=params)

    # ---------------- key/value state ----------------
    def kv_get(self, key: str, default: Any = None) -> Any:
        row = self.execute("SELECT value FROM kv WHERE key=?", (key,)).fetchone()
        if row is None:
            return default
        try:
            return json.loads(row[0])
        except Exception:
            return row[0]

    def kv_set(self, key: str, value: Any) -> None:
        self.execute(
            "INSERT INTO kv(key,value,updated) VALUES(?,?,?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated=excluded.updated",
            (key, json.dumps(value, default=str), utcnow()),
        )

    # ---------------- portfolio ----------------
    def get_positions(self, market: str) -> dict[str, tuple[float, float]]:
        rows = self.execute(
            "SELECT ticker, qty, avg_price FROM positions WHERE market=? AND qty != 0", (market,)
        ).fetchall()
        return {t: (q, p) for t, q, p in rows}

    def set_position(self, market: str, ticker: str, qty: float, avg_price: float) -> None:
        if abs(qty) < 1e-9:
            self.execute("DELETE FROM positions WHERE market=? AND ticker=?", (market, ticker))
        else:
            self.execute(
                "INSERT INTO positions VALUES(?,?,?,?,?) ON CONFLICT(market,ticker) DO UPDATE "
                "SET qty=excluded.qty, avg_price=excluded.avg_price, updated=excluded.updated",
                (market, ticker, qty, avg_price, utcnow()),
            )

    def get_cash(self, market: str) -> float | None:
        row = self.execute("SELECT amount FROM cash WHERE market=?", (market,)).fetchone()
        return None if row is None else float(row[0])

    def set_cash(self, market: str, amount: float) -> None:
        self.execute(
            "INSERT INTO cash VALUES(?,?,?) ON CONFLICT(market) DO UPDATE "
            "SET amount=excluded.amount, updated=excluded.updated",
            (market, amount, utcnow()),
        )

    # ---------------- journal ----------------
    def record_order(self, market, ticker, side, qty, price, status, reason, mode,
                     broker_id=None, client_id=None, ts=None) -> None:
        self.execute(
            "INSERT OR IGNORE INTO orders(ts,market,ticker,side,qty,price,status,broker_id,reason,mode,client_id)"
            " VALUES(?,?,?,?,?,?,?,?,?,?,?)",
            (ts or utcnow(), market, ticker, side, qty, price, status, broker_id, reason, mode, client_id),
        )

    def order_exists(self, client_id: str) -> bool:
        return self.execute("SELECT 1 FROM orders WHERE client_id=?", (client_id,)).fetchone() is not None

    def orders_today(self, market: str, day_prefix: str) -> int:
        row = self.execute(
            "SELECT COUNT(*) FROM orders WHERE market=? AND ts LIKE ? AND status IN ('filled','submitted')",
            (market, day_prefix + "%"),
        ).fetchone()
        return int(row[0])

    def record_equity(self, market, equity, cash, benchmark, mode, ts=None) -> None:
        self.execute(
            "INSERT OR REPLACE INTO equity VALUES(?,?,?,?,?,?)",
            (ts or utcnow(), market, equity, cash, benchmark, mode),
        )

    def equity_curve(self, market: str) -> pd.DataFrame:
        return self.query_df("SELECT * FROM equity WHERE market=? ORDER BY ts", (market,))

    def alert(self, level: str, message: str, market: str = "") -> None:
        self.execute("INSERT INTO alerts(ts,level,market,message) VALUES(?,?,?,?)",
                     (utcnow(), level, market, message))

    def save_signals(self, market: str, ts: str, df: pd.DataFrame) -> None:
        rows = [
            (ts, market, t, _f(r.get("ml")), _f(r.get("sentiment")), _f(r.get("manipulation")),
             _f(r.get("combined")), _f(r.get("target_weight")), r.get("flags", ""))
            for t, r in df.iterrows()
        ]
        with self._lock:
            self.conn.executemany("INSERT OR REPLACE INTO signals VALUES(?,?,?,?,?,?,?,?,?)", rows)
            self.conn.commit()

    def save_flags(self, market: str, ts: str, flags: dict[str, tuple[float, str]]) -> None:
        rows = [(ts, market, t, s, r) for t, (s, r) in flags.items()]
        with self._lock:
            self.conn.executemany("INSERT OR REPLACE INTO flags VALUES(?,?,?,?,?)", rows)
            self.conn.commit()

    def save_news(self, items: list[dict]) -> int:
        rows = [
            (i["url"], i["ticker"], i["market"], i["title"], i.get("source", ""),
             i["published"], i.get("sentiment"), i.get("promo"), utcnow())
            for i in items
        ]
        with self._lock:
            before = self.conn.total_changes
            self.conn.executemany("INSERT OR IGNORE INTO news VALUES(?,?,?,?,?,?,?,?,?)", rows)
            self.conn.commit()
            return self.conn.total_changes - before

    def news_df(self, market: str, since_iso: str) -> pd.DataFrame:
        return self.query_df(
            "SELECT * FROM news WHERE market=? AND published>=? ORDER BY published", (market, since_iso)
        )


def _f(x) -> float | None:
    try:
        return None if x is None or pd.isna(x) else float(x)
    except Exception:
        return None
