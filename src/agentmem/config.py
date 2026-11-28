"""Shared configuration so every project on the machine can use one memory store.

Resolution order (first wins): explicit arguments > environment variables >
config file (``$AGENTMEM_CONFIG`` or ``~/.agentmem/config.toml``) > defaults.

Example ``~/.agentmem/config.toml``::

    db = "~/.agentmem/memory.db"
    namespace = "me"
    embedder = "st"              # hashing | st[:model] | openai[:model]
    llm = "anthropic"            # anthropic[:model] | none
    reranker = "none"            # cross-encoder[:model] | llm | none
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

_ENV = {
    "db": "AGENTMEM_DB",
    "namespace": "AGENTMEM_NAMESPACE",
    "embedder": "AGENTMEM_EMBEDDER",
    "llm": "AGENTMEM_LLM",
    "reranker": "AGENTMEM_RERANKER",
}


def agentmem_home() -> Path:
    return Path(os.environ.get("AGENTMEM_HOME", "~/.agentmem")).expanduser()


def default_db_path() -> str:
    return str(agentmem_home() / "memory.db")


@dataclass
class Config:
    db: str = ""
    namespace: str = "default"
    embedder: str = "hashing"
    llm: str = "none"
    reranker: str = "none"

    def __post_init__(self) -> None:
        if not self.db:
            self.db = default_db_path()
        self.db = str(Path(self.db).expanduser()) if self.db != ":memory:" else self.db


def config_path() -> Path:
    return Path(os.environ.get("AGENTMEM_CONFIG", str(agentmem_home() / "config.toml"))).expanduser()


def load_config(path: str | Path | None = None, **overrides: Any) -> Config:
    values: dict[str, Any] = {}
    file = Path(path).expanduser() if path else config_path()
    if file.exists():
        with open(file, "rb") as fh:
            data = tomllib.load(fh)
        values.update({k: str(v) for k, v in data.items() if k in _ENV})
    for key, env in _ENV.items():
        if os.environ.get(env):
            values[key] = os.environ[env]
    values.update({k: v for k, v in overrides.items() if v is not None and k in _ENV})
    return Config(**{f.name: values[f.name] for f in fields(Config) if f.name in values})
