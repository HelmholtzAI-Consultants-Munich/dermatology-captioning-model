from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "config" / "default.yaml"


@dataclass
class Config:
    raw: Dict[str, Any] = field(default_factory=dict)
    path: Optional[Path] = None

    @classmethod
    def load(cls, path: Path | str | None = None, **overrides) -> "Config":
        path = Path(path or DEFAULT_CONFIG)
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        for key, value in overrides.items():
            if value is not None:
                cursor = data
                *parents, leaf = key.split(".")
                for parent in parents:
                    cursor = cursor.setdefault(parent, {})
                cursor[leaf] = value
        return cls(raw=data, path=path)

    def get(self, dotted: str, default=None):
        cursor: Any = self.raw
        for part in dotted.split("."):
            if not isinstance(cursor, dict) or part not in cursor:
                return default
            cursor = cursor[part]
        return cursor

    @property
    def root(self) -> Path:
        return Path(self.get("paths.root", ".")).expanduser()

    def path_for(self, dotted: str, default: str | None = None) -> Path:
        value = self.get(dotted, default)
        if value is None:
            raise KeyError(f"{dotted} is not set in {self.path}")
        candidate = Path(value).expanduser()
        return candidate if candidate.is_absolute() else self.root / candidate
