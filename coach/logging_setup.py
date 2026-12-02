"""Logging with a filter that redacts anything that looks like an API key."""
from __future__ import annotations
import logging
import re
from . import config

_SECRET = re.compile(r"(sk-[A-Za-z0-9_\-]{8,}|api[_-]?key\s*[=:]\s*\S+)", re.I)
_configured = False


class _Redact(logging.Filter):
    def filter(self, record):
        record.msg = _SECRET.sub("[REDACTED]", str(record.msg))
        if record.args:
            record.args = tuple(_SECRET.sub("[REDACTED]", str(a)) if isinstance(a, str) else a for a in (record.args if isinstance(record.args, tuple) else (record.args,)))
        return True


def setup_logging() -> logging.Logger:
    global _configured
    root = logging.getLogger("coach")
    if not _configured:
        root.setLevel(getattr(logging, config.LOG_LEVEL, logging.INFO))
        fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
        h = logging.StreamHandler(); h.setFormatter(fmt); h.addFilter(_Redact()); root.addHandler(h)
        if config.LOG_FILE:
            fh = logging.FileHandler(config.LOG_FILE, encoding="utf-8"); fh.setFormatter(fmt); fh.addFilter(_Redact()); root.addHandler(fh)
        root.propagate = False
        _configured = True
        root.info("startup: embedder=%s nli=%s llm=%s", config.EMBEDDER, config.USE_NLI, config.anthropic_api_key() is not None)
    return root


def get_logger(name: str) -> logging.Logger:
    setup_logging()
    return logging.getLogger(f"coach.{name}")
