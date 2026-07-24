"""Shared logging helpers for labs.

Goal: one place to set log format so every lab looks the same in the terminal.
"""

from __future__ import annotations

import logging

# Labs call setup_logging() at startup instead of their own basicConfig.
_LOG_FORMAT = "[%(levelname)s] %(name)s: %(message)s"


def setup_logging(level: int = logging.INFO) -> None:
    """Configure the root logger once (safe to call from multiple modules)."""
    root = logging.getLogger()
    if root.handlers:
        # Already configured (e.g. another lab module called this first).
        return
    logging.basicConfig(level=level, format=_LOG_FORMAT)
