"""Ctrl+C and SIGTERM (for example a preempted cloud instance) both stop a job cleanly: the attempt
is recorded as interrupted, Ray shuts down, and the run can be resumed.

Installed explicitly, because a process started in the background may inherit SIGINT as ignored,
and installed again after ray.init, which replaces the SIGTERM handler.
"""

from __future__ import annotations

import signal
import threading


def _interrupt(signum, frame):
    raise KeyboardInterrupt


def install() -> None:
    if threading.current_thread() is not threading.main_thread():
        return
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, _interrupt)
