"""Price data providers.

YFinanceProvider  - free daily OHLCV for US, NSE (.NS), BSE (.BO), Hong Kong (.HK),
                    Shanghai (.SS) and Shenzhen (.SZ) tickers, cached locally.
SyntheticProvider - realistic fake markets (factor structure, regimes, planted
                    pump-and-dump events) for offline demos and tests.
"""
from __future__ import annotations

import logging
import os
import time as _time
from abc import ABC, abstractmethod
from datetime import date, datetime, time as dtime, timedelta, timezone
from pathlib import Path
from zlib import crc32
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)
logging.getLogger("yfinance").setLevel(logging.CRITICAL)   # one line per dead company buried real errors
COLS = ["open", "high", "low", "close", "volume"]


class PriceProvider(ABC):
    @abstractmethod
    def history(self, tickers: list[str], start: date, end: date | None = None) -> dict[str, pd.DataFrame]:
        """Daily OHLCV per ticker, index = tz-naive DatetimeIndex, columns = COLS."""

    def latest_prices(self, tickers: list[str]) -> dict[str, float]:
        end = date.today()
        hist = self.history(tickers, end - timedelta(days=10), end)
        return {t: float(df["close"].iloc[-1]) for t, df in hist.items() if len(df)}


def to_panel(hist: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """dict[ticker -> OHLCV] -> dict[field -> DataFrame(date x ticker)]."""
    if not hist:
        return {c: pd.DataFrame() for c in COLS}
    out = {}
    for c in COLS:
        out[c] = pd.DataFrame({t: df[c] for t, df in hist.items() if c in df}).sort_index()
    return out


_SPLITS = (2, 3, 4, 5, 6, 8, 10, 15, 20, 25, 50, 100)


def repair_jumps(df: pd.DataFrame, back_within: int = 40) -> pd.DataFrame:
    """Free data sometimes misses a split, for a few days or for good, which looks like a 50-90% crash
    or a 10x gain that never happened. A jump is treated as fake only if it is very large AND a clean
    split ratio (1/2, 1/5, 1/10...) or it jumps straight back; real crashes are neither."""
    c = df["close"].to_numpy(float).copy()
    if len(c) < 3:
        return df
    with np.errstate(divide="ignore", invalid="ignore"):
        step = c[1:] / c[:-1]
    if not ((step <= 0.42) | (step >= 2.4)).any():           # nothing suspicious (almost always)
        return df
    fix = np.ones(len(c))
    i = 1
    while i < len(c):
        r = c[i] / c[i - 1] if c[i - 1] > 0 else 1.0
        if 0.42 < r < 2.4 or not np.isfinite(r) or r <= 0:
            i += 1
            continue
        end = next((j for j in range(i + 1, min(len(c), i + back_within))
                    if c[j - 1] > 0 and 0.75 < (c[j] / c[j - 1]) * r < 1.33), None)
        k = r if r > 1 else 1 / r
        clean = min(_SPLITS, key=lambda x: abs(k / x - 1))
        is_split = abs(k / clean - 1) < 0.06 and clean > 2
        if end is not None:                                  # jumped away and straight back: rescale those days
            f = 1 / (clean if r > 1 else 1 / clean) if is_split or clean == 2 else c[i - 1] / c[i]
            fix[i:end] *= f
            c[i:end] *= f
            i = end + 1
        elif is_split:                                       # split never applied to the past: apply it
            f = float(clean if r > 1 else 1 / clean)
            fix[:i] *= f
            c[:i] *= f
            i += 1
        else:
            i += 1
    if (fix == 1).all():
        return df
    out = df.copy()
    for k in ("open", "high", "low", "close"):
        out[k] = out[k] * fix
    out["volume"] = out["volume"] / fix
    return out


# exchange close per ticker suffix (Yahoo style); anything else is treated as US
_CLOSE = {".NS": ("Asia/Kolkata", dtime(15, 30)), ".BO": ("Asia/Kolkata", dtime(15, 30)),
          ".HK": ("Asia/Hong_Kong", dtime(16, 0)), ".SS": ("Asia/Shanghai", dtime(15, 0)),
          ".SZ": ("Asia/Shanghai", dtime(15, 0)), "^NSEI": ("Asia/Kolkata", dtime(15, 30)),
          "^BSESN": ("Asia/Kolkata", dtime(15, 30)), "^HSI": ("Asia/Hong_Kong", dtime(16, 0))}
SETTLE = timedelta(minutes=15)          # free data is delayed: the final bar appears a little after the close
SETTLE_HK = timedelta(minutes=45)       # Hong Kong sets its last price in an auction until about 16:10 (wrong on 24 and 28 Dec at 16:20)


def last_close_moment(ticker: str, now: datetime | None = None) -> datetime:
    """When this ticker's exchange last closed (weekdays; holidays only cost an extra look)."""
    tz, close = _CLOSE.get(ticker) or _CLOSE.get(ticker[-3:]) or ("America/New_York", dtime(16, 0))
    zone = ZoneInfo(tz)
    local = (now or datetime.now(timezone.utc)).astimezone(zone)
    d = local.date()
    while d.weekday() >= 5 or datetime.combine(d, close, tzinfo=zone) > local:
        d -= timedelta(days=1)
    return datetime.combine(d, close, tzinfo=zone)


# ----------------------------------------------------------------------------
class YFinanceProvider(PriceProvider):
    def __init__(self, cache_dir: str | Path, chunk: int = 40, pause_s: float = 1.5):
        self.cache = Path(cache_dir)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.chunk = chunk
        self.pause_s = pause_s
        self._tried: dict[str, float] = {}      # last download attempt per ticker (to space retries)

    def _cache_path(self, t: str) -> Path:
        safe = t.replace("^", "IDX_").replace("/", "_").replace("&", "AND")
        return self.cache / f"{safe}.csv"

    def _filled_from(self, t: str, cached: pd.DataFrame) -> date:
        """Earliest date this ticker's cache was ever requested from (a stock listed later
        than that simply has no older rows, so it is not fetched again)."""
        p = self._cache_path(t).with_suffix(".from")
        try:
            return min(date.fromisoformat(p.read_text().strip()), cached.index[0].date())
        except Exception:
            return cached.index[0].date()

    def _set_filled_from(self, t: str, start: date) -> None:
        p = self._cache_path(t).with_suffix(".from")
        try:
            old = date.fromisoformat(p.read_text().strip())
            start = min(start, old)
        except Exception:
            pass
        try:
            p.write_text(start.isoformat())
        except Exception:
            pass

    def _load_cache(self, t: str) -> pd.DataFrame | None:
        p = self._cache_path(t)
        if not p.exists():
            return None
        df = pd.read_csv(p, index_col=0, parse_dates=True)
        return df[COLS] if set(COLS) <= set(df.columns) else None

    def _up_to_date(self, t: str, cached: pd.DataFrame, end: date) -> bool:
        """True only if the cache holds the FINAL bar of the last finished session. A bar saved
        while the market was open is a half-day price and must be downloaded again."""
        closed = last_close_moment(t)
        target = min(end, closed.date())
        last = cached.index[-1].date()
        if target < closed.date():                          # asked about the past only
            return last >= target
        try:
            saved = datetime.fromtimestamp(self._cache_path(t).stat().st_mtime, timezone.utc)
        except OSError:
            return False
        if last >= target and saved >= closed + (SETTLE_HK if t.endswith(".HK") or t == "^HSI" else SETTLE):
            return True
        return _time.time() - self._tried.get(t, 0) < 240    # tried a moment ago: don't hammer Yahoo

    @staticmethod
    def _join(old: pd.DataFrame, new: pd.DataFrame) -> tuple[pd.DataFrame, float]:
        """Put new bars on top of cached ones. Yahoo rewrites old prices after dividends and splits,
        so the cached part is rescaled to match; returns (joined, scale applied to the old part)."""
        ratio = 1.0
        both = new.index.intersection(old.index[:-1])       # the last cached bar may be a half-day price
        if len(both) and float(old.at[both[0], "close"]) > 0:
            ratio = float(new.at[both[0], "close"]) / float(old.at[both[0], "close"])
        # everything the new download doesn't have: older history, and days Yahoo left out this time
        # (22 Dec: a long download of the NIFTY fund came back without its last sessions)
        head = old[(old.index < new.index[0]) | (~old.index.isin(new.index) & (old.index < old.index[-1]))].copy()
        if abs(ratio - 1) > 1e-4:
            head[["open", "high", "low", "close"]] *= ratio
        df = pd.concat([head, new])
        return df[~df.index.duplicated(keep="last")].sort_index(), ratio

    def _known_missing(self, t: str) -> bool:
        """Asked within the last 2 days and Yahoo had nothing (merged or delisted company)."""
        try:
            return _time.time() - self._cache_path(t).with_suffix(".none").stat().st_mtime < 2 * 86400
        except OSError:
            return False

    def _save(self, t: str, df: pd.DataFrame) -> None:
        p = self._cache_path(t)                             # two services share the cache: swap in one step
        tmp = p.with_suffix(f".{os.getpid()}.tmp")
        df.to_csv(tmp)
        os.replace(tmp, p)

    def history(self, tickers, start, end=None):
        import yfinance as yf  # imported lazily so tests don't need it

        end = end or date.today()
        out: dict[str, pd.DataFrame] = {}
        need: dict[str, date] = {}
        for t in tickers:
            cached = self._load_cache(t)
            if cached is not None and len(cached):
                out[t] = cached
                # older history asked for than the cache was ever filled from -> fetch the gap once
                if start < self._filled_from(t, cached) - timedelta(days=7):
                    need[t] = start
                    continue
                if self._up_to_date(t, cached, end):
                    continue
                need[t] = max(start, cached.index[-1].date() - timedelta(days=10))
            elif not self._known_missing(t):
                need[t] = start
        todo = list(need)
        for i in range(0, len(todo), self.chunk):
            batch = todo[i:i + self.chunk]
            fetch_start = min(need[t] for t in batch)
            for t in batch:
                self._tried[t] = _time.time()
            try:
                raw = yf.download(batch, start=fetch_start.isoformat(),
                                  end=(end + timedelta(days=1)).isoformat(), auto_adjust=True,
                                  group_by="ticker", threads=True, progress=False)
            except Exception as e:  # network errors must never crash the bot
                log.warning("yfinance download failed for %s...: %s", batch[:3], e)
                continue
            got = []
            for t in batch:
                try:
                    df = raw[t] if isinstance(raw.columns, pd.MultiIndex) else raw
                    df = df.rename(columns=str.lower)[COLS].dropna(subset=["close"])
                except Exception:
                    continue
                if df.empty:
                    continue
                got.append(t)
                df.index = pd.to_datetime(df.index).tz_localize(None)
                if t in out:
                    df, ratio = self._join(out[t], df)
                    if abs(ratio - 1) > 0.15:               # a split: volumes change too, take it all again
                        full = self._full(t, self._filled_from(t, out[t]), end)
                        df = full if full is not None else df
                out[t] = df
                self._save(t, df)
                self._set_filled_from(t, need[t])
            if len(got) >= len(batch) / 2:                  # Yahoo is answering, so the silent ones don't exist
                for t in batch:
                    if t not in out:
                        self._cache_path(t).with_suffix(".none").touch()
            elif len(batch) > 3:
                log.warning("Yahoo answered for only %d of %d tickers", len(got), len(batch))
            if i + self.chunk < len(todo):
                _time.sleep(self.pause_s)
        lo = pd.Timestamp(start)
        return {t: repair_jumps(df[df.index >= lo]) for t, df in out.items() if len(df)}

    def _full(self, t: str, start: date, end: date) -> pd.DataFrame | None:
        import yfinance as yf
        try:
            raw = yf.download([t], start=start.isoformat(), end=(end + timedelta(days=1)).isoformat(),
                              auto_adjust=True, group_by="ticker", threads=False, progress=False)
            df = raw[t] if isinstance(raw.columns, pd.MultiIndex) else raw
            df = df.rename(columns=str.lower)[COLS].dropna(subset=["close"])
            df.index = pd.to_datetime(df.index).tz_localize(None)
            return df if len(df) else None
        except Exception as e:
            log.warning("full re-download failed for %s: %s", t, e)
            return None

    def latest_prices(self, tickers):
        """Intraday last trade (1-minute bars); falls back to last close."""
        import yfinance as yf

        prices: dict[str, float] = {}
        try:
            raw = yf.download(tickers, period="1d", interval="1m", group_by="ticker",
                              threads=True, progress=False, auto_adjust=True)
            for t in tickers:
                try:
                    df = raw[t] if isinstance(raw.columns, pd.MultiIndex) else raw
                    s = df["Close"].dropna()
                    if len(s):
                        prices[t] = float(s.iloc[-1])
                except Exception:
                    pass
        except Exception as e:
            log.warning("intraday quote fetch failed: %s", e)
        missing = [t for t in tickers if t not in prices]
        if missing:
            prices.update(super().latest_prices(missing))
        return prices


# ----------------------------------------------------------------------------
class SyntheticProvider(PriceProvider):
    """Fake but realistic markets. Deterministic for a given seed.

    Built-in structure the models can (weakly) learn:
      * market factor with bull/bear regimes, sector factors, betas
      * a slow-moving latent "quality/momentum" alpha per stock (weak, like real life)
      * short-term reversal
      * planted pump-and-dump episodes in the least liquid names (recorded in .events)
    """

    def __init__(self, seed: int = 7, years: int = 6, end: date | None = None,
                 n_pumps: int = 6, alpha_strength: float = 1.0):
        self.seed = seed
        self.years = years
        self.end = end or date.today()
        self.n_pumps = n_pumps
        self.alpha_strength = alpha_strength
        self.events: list[dict] = []
        self._cache: dict[tuple, dict[str, pd.DataFrame]] = {}

    def _generate(self, tickers: tuple[str, ...]) -> dict[str, pd.DataFrame]:
        key = tickers
        if key in self._cache:
            return self._cache[key]
        rng = np.random.default_rng(self.seed + crc32(",".join(tickers).encode()) % 10_000)
        dates = pd.bdate_range(end=pd.Timestamp(self.end), periods=int(252 * self.years))
        T, N = len(dates), len(tickers)

        # --- market factor with regimes
        regime = np.zeros(T)
        state, t = 1, 0
        while t < T:
            dur = int(rng.integers(120, 400) if state == 1 else rng.integers(40, 160))
            regime[t:t + dur] = state
            state, t = -state, t + dur
        mkt_mu = np.where(regime > 0, 0.0006, -0.0008)
        mkt_sig = np.where(regime > 0, 0.008, 0.016)
        mkt = rng.normal(mkt_mu, mkt_sig)

        n_sec = 6
        sec_of = np.array([crc32(x.encode()) % n_sec for x in tickers])
        sec_ret = rng.normal(0, 0.006, size=(T, n_sec))
        beta = rng.uniform(0.6, 1.4, N)
        idio_vol = rng.uniform(0.010, 0.022, N)

        # latent alpha: AR(1), weak and persistent
        alpha = np.zeros((T, N))
        a = rng.normal(0, 1, N)
        for i in range(T):
            a = 0.985 * a + np.sqrt(1 - 0.985 ** 2) * rng.normal(0, 1, N)
            alpha[i] = a
        drift = 0.0006 * self.alpha_strength * alpha

        eps = rng.normal(0, 1, size=(T, N)) * idio_vol
        ret = beta * mkt[:, None] + sec_ret[:, sec_of] + drift + eps
        for i in range(1, T):  # short-term reversal
            ret[i] -= 0.06 * eps[i - 1]

        base_turnover = np.exp(rng.uniform(np.log(5e7), np.log(5e9), N))
        price0 = np.exp(rng.uniform(np.log(80), np.log(3000), N))

        # --- planted pump-and-dumps in the least liquid names
        illiquid = np.argsort(base_turnover)[: max(1, N // 4)]
        vol_mult = np.ones((T, N))
        self.events = []
        for k in range(self.n_pumps):
            j = int(rng.choice(illiquid))
            s = int(rng.integers(300, T - 40))
            up, down = int(rng.integers(6, 12)), int(rng.integers(6, 12))
            pump_total = rng.uniform(0.35, 0.8)
            dump_total = rng.uniform(0.35, 0.55)
            ret[s:s + up, j] = np.log1p(pump_total) / up + rng.normal(0, 0.004, up)
            ret[s + up:s + up + down, j] = np.log1p(-dump_total) / down + rng.normal(0, 0.006, down)
            vol_mult[s:s + up, j] = rng.uniform(4, 10, up)
            vol_mult[s + up:s + up + down, j] = rng.uniform(2, 5, down)
            self.events.append({"ticker": tickers[j], "start": dates[s], "peak": dates[s + up - 1],
                                "end": dates[min(T - 1, s + up + down - 1)]})

        close = price0 * np.exp(np.cumsum(ret, axis=0))
        out = {}
        for j, tk in enumerate(tickers):
            c = close[:, j]
            prev = np.concatenate([[c[0]], c[:-1]])
            gap = rng.normal(0, idio_vol[j] * 0.3, T)
            o = prev * np.exp(gap)
            rng_hi = np.abs(rng.normal(0, idio_vol[j] * 0.6, T))
            rng_lo = np.abs(rng.normal(0, idio_vol[j] * 0.6, T))
            h = np.maximum(o, c) * np.exp(rng_hi)
            lo = np.minimum(o, c) * np.exp(-rng_lo)
            turnover = base_turnover[j] * np.exp(rng.normal(0, 0.25, T)) * \
                (1 + 15 * np.abs(ret[:, j])) * vol_mult[:, j]
            v = np.round(turnover / c)
            out[tk] = pd.DataFrame({"open": o, "high": h, "low": lo, "close": c, "volume": v}, index=dates)
        # equal-weight benchmark, exposed under common index tickers
        bench_ret = np.mean(ret, axis=1)
        b = 1000 * np.exp(np.cumsum(bench_ret))
        bench = pd.DataFrame({"open": b, "high": b, "low": b, "close": b, "volume": 1e9}, index=dates)
        for name in ("^NSEI", "SPY", "^HSI", "^GSPC", "BENCH"):
            out[name] = bench
        self._cache[key] = out
        return out

    def history(self, tickers, start, end=None):
        stocks = tuple(t for t in tickers if not (t.startswith("^") or t in ("SPY", "BENCH")))
        superset = next((k for k in reversed(list(self._cache)) if set(stocks) <= set(k)), None)
        if superset is not None:      # subsets (quotes, single tickers) come from the same market
            full = self._cache[superset]
        elif not stocks:
            return {}
        else:
            full = self._generate(stocks)
        lo, hi = pd.Timestamp(start), pd.Timestamp(end or self.end)
        return {t: full[t].loc[lo:hi] for t in tickers if t in full}


class ReplayProvider(PriceProvider):
    """Wraps another provider and hides everything after `asof` — used to replay
    history day by day through the live engine (paper-trading simulation)."""

    def __init__(self, inner: PriceProvider, asof: date):
        self.inner = inner
        self.asof = pd.Timestamp(asof)

    def history(self, tickers, start, end=None):
        end_ts = min(pd.Timestamp(end), self.asof) if end else self.asof
        full = self.inner.history(tickers, start, end_ts.date())
        return {t: df.loc[:end_ts] for t, df in full.items()}

    def latest_prices(self, tickers):
        hist = self.history(tickers, (self.asof - pd.Timedelta(days=10)).date())
        return {t: float(df["close"].iloc[-1]) for t, df in hist.items() if len(df)}
