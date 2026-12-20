"""Configuration loading: YAML settings + .env secrets."""
from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_env(path: str | Path = ROOT / ".env") -> None:
    """Minimal .env loader (KEY=VALUE per line). Never overrides real env vars."""
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key, val = key.strip(), val.strip().strip('"').strip("'")
        os.environ.setdefault(key, val)


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


class Config:
    """Nested dict with dotted-path access: cfg.get('risk.max_position_pct')."""

    def __init__(self, data: dict, path: Path | None = None):
        self.data = data
        self.path = path

    @classmethod
    def load(cls, path: str | Path | None = None, overrides: dict | None = None) -> "Config":
        load_env()
        p = Path(path) if path else ROOT / "config" / "settings.yaml"
        data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        if overrides:
            data = _deep_merge(data, overrides)
        return cls(data, p)

    def get(self, dotted: str, default: Any = None) -> Any:
        node: Any = self.data
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def set(self, dotted: str, value: Any) -> None:
        parts = dotted.split(".")
        node = self.data
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = value

    def market(self, name: str) -> dict:
        return self.data["markets"][name]

    def enabled_markets(self) -> list[str]:
        return [m for m, c in self.data.get("markets", {}).items() if c.get("enabled")]

    def resolve(self, rel: str) -> Path:
        """Resolve a path from the config relative to the project root."""
        p = Path(rel)
        return p if p.is_absolute() else ROOT / p

    @staticmethod
    def secret(name: str) -> str | None:
        v = os.environ.get(name)
        return v if v else None
