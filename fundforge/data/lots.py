"""How many shares you must buy at once. India and the US: 1. Hong Kong: each company sets its own
"board lot" (100, 400, 1,000...), listed in the exchange's own file. Getting this wrong makes a small
paper account buy amounts no real broker would accept."""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

log = logging.getLogger(__name__)
HKEX_LIST = "https://www.hkex.com.hk/eng/services/trading/securities/securitieslists/ListOfSecurities.xlsx"
_MEM: dict[str, dict[str, int]] = {}


def _download(data_dir: str) -> dict[str, int]:
    import io

    import pandas as pd
    import requests
    r = requests.get(HKEX_LIST, timeout=60)
    r.raise_for_status()
    raw = pd.read_excel(io.BytesIO(r.content), header=None, dtype=str)
    head = next(i for i in range(min(10, len(raw))) if "Stock Code" in [str(x).strip() for x in raw.iloc[i]])
    df = raw.iloc[head + 1:].copy()
    df.columns = [str(x).strip() for x in raw.iloc[head]]
    out = {}
    for code, lot in zip(df["Stock Code"], df["Board Lot"]):
        try:
            out[f"{int(code):04d}.HK"] = int(str(lot).replace(",", ""))
        except (TypeError, ValueError):
            continue
    if len(out) < 1000:
        raise ValueError(f"only {len(out)} lots read")
    return out


def hk_lots(data_dir: str = "data", max_age_days: int = 30) -> dict[str, int]:
    if data_dir in _MEM:
        return _MEM[data_dir]
    p = Path(data_dir) / "hk_lots.json"
    have = json.loads(p.read_text()) if p.exists() else {}
    if not have or time.time() - p.stat().st_mtime > max_age_days * 86400:
        try:
            have = _download(data_dir)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(have))
        except Exception as e:
            log.warning("Hong Kong lot list not refreshed: %s", e)
    if have:
        _MEM[data_dir] = have
    return have


class Lots:
    """lots[ticker] -> shares per lot, with a default for unknown names."""

    def __init__(self, default: int = 1, table: dict[str, int] | None = None):
        self.default, self.table = max(1, int(default)), table or {}

    def __getitem__(self, t: str) -> int:
        return int(self.table.get(t) or self.default)


def lots_for(cfg, market: str) -> Lots:
    mc = cfg.market(market)
    table = hk_lots() if str(mc.get("lots", "")) == "hkex" else {}
    return Lots(int(mc.get("lot_size", 1) or 1), table)


def as_lots(x) -> Lots:
    return x if isinstance(x, Lots) else Lots(int(x or 1))
