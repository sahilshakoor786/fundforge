"""Risk manager — deterministic rules with the final say over every order.

No model, LLM or signal can override these. Selling (risk-reducing) is always
allowed; buying is blocked whenever any guard trips.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field

from ..storage import Store
from ..strategy.portfolio import PlannedOrder

log = logging.getLogger(__name__)


@dataclass
class RiskDecision:
    approved: list[PlannedOrder] = field(default_factory=list)
    rejected: list[tuple[PlannedOrder, str]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


class RiskManager:
    def __init__(self, risk_cfg: dict, store: Store, notifier=None):
        self.c = risk_cfg
        self.store = store
        self.notifier = notifier
        self.exclusions = {x.upper() for x in risk_cfg.get("exclusions", [])}

    # ------------------------------------------------------------ switches
    def kill_switch_on(self, market: str | None = None) -> bool:
        if self.store.kv_get("kill_switch", False):
            return True
        return bool(market and self.store.kv_get(f"kill:{market}", False))

    def trip_kill(self, reason: str, market: str | None = None) -> None:
        key = f"kill:{market}" if market else "kill_switch"
        if self.store.kv_get(key, False):
            return
        self.store.kv_set(key, True)
        self.store.kv_set(key + ":reason", reason)
        msg = f"KILL SWITCH {'(' + market + ') ' if market else ''}tripped: {reason}"
        log.error(msg)
        self.store.alert("CRITICAL", msg, market or "")
        if self.notifier:
            self.notifier.send(f"🛑 {msg}\nNew buying is stopped. Run `python -m fundforge resume` after you review.")

    def resume(self, market: str | None = None) -> None:
        keys = [f"kill:{market}"] if market else ["kill_switch"] + [
            k for (k,) in self.store.execute("SELECT key FROM kv WHERE key LIKE 'kill:%'").fetchall()
            if not k.endswith(":reason")]
        for k in keys:
            self.store.kv_set(k, False)
        # reset drawdown peaks so a resumed sleeve isn't instantly re-killed
        for (k,) in self.store.execute("SELECT key FROM kv WHERE key LIKE 'peak:%'").fetchall():
            if market is None or k == f"peak:{market}":
                self.store.execute("DELETE FROM kv WHERE key=?", (k,))
        self.store.alert("INFO", f"resumed {market or 'all markets'}", market or "")

    # ------------------------------------------------------------ equity guards
    def update_equity(self, market: str, equity: float, day: str) -> list[str]:
        events = []
        peak = float(self.store.kv_get(f"peak:{market}", equity) or equity)
        peak = max(peak, equity)
        self.store.kv_set(f"peak:{market}", peak)
        dd = 1 - equity / peak if peak > 0 else 0.0
        if dd >= self.c.get("max_drawdown_kill_pct", 0.15):
            self.trip_kill(f"drawdown {dd:.1%} from peak {peak:,.0f}", market)
            events.append("kill")
        # daily loss, close-to-close. A bad day blocks buying until the next
        # session closes without another big loss.
        prev = self.store.kv_get(f"last_equity:{market}")
        prev_day = self.store.kv_get(f"last_equity_day:{market}")
        if prev_day != day:
            self.store.kv_set(f"prev_close_equity:{market}", prev)
        base = self.store.kv_get(f"prev_close_equity:{market}")
        self.store.kv_set(f"last_equity:{market}", equity)
        self.store.kv_set(f"last_equity_day:{market}", day)
        day_ret = equity / float(base) - 1 if base else 0.0
        if day_ret <= -self.c.get("daily_loss_halt_pct", 0.03):
            self._halt(market, day, day_ret)
            self.store.kv_set(f"halt_next:{market}", True)
            events.append("halt")
        elif prev_day != day:
            self.store.kv_set(f"halt_next:{market}", False)
        return events

    def _halt(self, market: str, day: str, day_ret: float) -> None:
        if self.store.kv_get(f"halt:{market}:{day}", False):
            return
        self.store.kv_set(f"halt:{market}:{day}", True)
        self.store.alert("WARN", f"daily loss {day_ret:.1%}: new buys halted", market)
        if self.notifier:
            self.notifier.send(f"⚠️ {market}: down {day_ret:.1%} on the day, new buys halted.")

    def intraday_check(self, market: str, equity_now: float, day: str) -> bool:
        """Called right before orders go out: compare live equity with the last close."""
        last = self.store.kv_get(f"last_equity:{market}")
        if last and equity_now / float(last) - 1 <= -self.c.get("daily_loss_halt_pct", 0.03):
            self._halt(market, day, equity_now / float(last) - 1)
            return False
        return True

    def can_buy(self, market: str, day: str) -> tuple[bool, str]:
        if self.store.kv_get("kill_switch", False):
            return False, "global kill switch"
        if self.store.kv_get(f"kill:{market}", False):
            return False, f"{market} kill switch"
        if self.store.kv_get(f"halt:{market}:{day}", False):
            return False, "daily loss halt (today)"
        if self.store.kv_get(f"halt_next:{market}", False):
            return False, "daily loss halt (after a big down day)"
        return True, ""

    # ------------------------------------------------------------ order checks
    def check_orders(self, market: str, orders: list[PlannedOrder], equity: float, cash: float,
                     positions: dict[str, float], last_close: dict[str, float],
                     data_age_days: float, day: str, cost_bps: float = 10.0,
                     fractional: bool = False, max_position_pct: float | None = None, lots=1) -> RiskDecision:
        dec = RiskDecision()
        buy_ok, why = self.can_buy(market, day)
        if data_age_days > self.c.get("stale_data_days", 4):
            buy_ok, why = False, f"stale price data ({data_age_days:.0f} days old)"
        if not buy_ok:
            dec.notes.append(f"buys blocked: {why}")
        max_orders = int(self.c.get("max_orders_per_day", 30))
        used = self.store.orders_today(market, day)
        sanity = self.c.get("price_sanity_pct", 0.06)
        pos_pct = (max_position_pct if max_position_pct is not None
                   else self.c.get("max_position_pct", 0.15))
        max_pos_val = pos_pct * equity
        # A single order may always be as large as one full position: with few
        # positions (small accounts) the position cap is above the order cap.
        max_ord_val = max(self.c.get("max_order_value_pct", 0.20), pos_pct) * equity
        min_cash = (1 - self.c.get("max_gross_exposure", 0.95)) * equity
        cost = cost_bps / 1e4
        avail = cash

        from ..data.lots import as_lots
        lot_of = as_lots(lots)

        def _fit(value: float, px: float, t: str = "") -> float:
            q = max(value, 0) / px
            return math.floor(q * 1e4) / 1e4 if fractional else float(math.floor(q / lot_of[t]) * lot_of[t])

        for o in orders:
            if used + len(dec.approved) >= max_orders:
                dec.rejected.append((o, "max orders per day reached"))
                continue
            if o.qty <= 0 or not math.isfinite(o.qty):
                dec.rejected.append((o, "invalid quantity"))
                continue
            ref = last_close.get(o.ticker)
            if ref and abs(o.ref_price / ref - 1) > sanity:
                dec.rejected.append((o, f"price {o.ref_price:.2f} is >{sanity:.0%} from last close {ref:.2f}"))
                continue
            if o.side == "SELL":
                held = positions.get(o.ticker, 0.0)
                if not self.c.get("allow_short", False) and o.qty > held + 1e-9:
                    if held <= 0:
                        dec.rejected.append((o, "would open a short position"))
                        continue
                    o.qty = held
                    o.reason += " (clipped to holding)"
                avail += o.qty * o.ref_price * (1 - cost)
                dec.approved.append(o)
                continue
            # ---- BUY checks
            if not buy_ok:
                dec.rejected.append((o, why))
                continue
            if o.ticker.upper() in self.exclusions:
                dec.rejected.append((o, "on exclusion list (insider-trading / employer rules)"))
                continue
            val = o.qty * o.ref_price
            if val > max_ord_val:
                q = _fit(max_ord_val, o.ref_price, o.ticker)
                if q <= 0:
                    dec.rejected.append((o, f"order value {val:,.0f} exceeds limit {max_ord_val:,.0f}"))
                    continue
                o.qty = q
                o.reason += " (clipped to order limit)"
                val = o.qty * o.ref_price
            cur_val = positions.get(o.ticker, 0.0) * o.ref_price
            room = max_pos_val * 1.02 - cur_val
            if val > room:
                new_qty = _fit(room, o.ref_price, o.ticker)
                if new_qty <= 0:
                    dec.rejected.append((o, "position limit"))
                    continue
                o.qty, val = new_qty, new_qty * o.ref_price
                o.reason += " (cut to position limit)"
            spend_cap = avail - min_cash
            if val * (1 + cost) > spend_cap:
                new_qty = _fit(spend_cap, o.ref_price * (1 + cost), o.ticker)
                if new_qty <= 0:
                    dec.rejected.append((o, "insufficient cash (keeping cash buffer)"))
                    continue
                o.qty, val = new_qty, new_qty * o.ref_price
                o.reason += " (cut to available cash)"
            avail -= val * (1 + cost)
            dec.approved.append(o)
        return dec
