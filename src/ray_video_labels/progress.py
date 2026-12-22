"""Progress messages: stderr only, so stdout stays clean for results and JSON."""

from __future__ import annotations

import sys


def say(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def step(n: int, total: int, message: str) -> None:
    """One line per item; on a terminal the line is rewritten in place."""
    if sys.stderr.isatty():
        end = "\n" if n == total else ""
        print(f"\r  [{n}/{total}] {message}\033[K", end=end, file=sys.stderr, flush=True)
    else:
        print(f"  [{n}/{total}] {message}", file=sys.stderr, flush=True)


def human_bytes(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1000 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1000
    return f"{n:.1f} GB"
