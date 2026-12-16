"""Utility functions for the TCustomer Message Classifier."""

from __future__ import annotations

import re
import time
from collections.abc import Generator
from contextlib import contextmanager

_RESET = "\033[0m"
_GREEN = "\033[32m"
_RED = "\033[31m"
_YELLOW = "\033[33m"
_GREY = "\033[38;5;244m"

_TERMINAL_SEQUENCES = re.compile(
    # OSC, including terminal hyperlinks and title changes.
    r"(?:\x1b\]|\x9d)[^\x07\x1b\x90\x98\x9c-\x9f]*(?:\x07|\x1b\\|\x9c)"
    # Other terminated control strings.
    r"|(?:\x1b[P^_X]|[\x90\x98\x9e\x9f])[^\x1b\x90\x98\x9c-\x9f]*(?:\x1b\\|\x9c)"
    # CSI, including colors, cursor movement, and screen clearing.
    r"|(?:\x1b\[|\x9b)[0-?]*[ -/]*[@-~]"
    # Other escape sequences.
    r"|\x1b[ -/]*[0-~]"
)
_TERMINAL_CONTROLS = re.compile(r"[\x00-\x09\x0b-\x1f\x7f-\x9f]")


@contextmanager
def print_elapsed_time() -> Generator[None, None, None]:
    """Print the elapsed time after the wrapped block finishes."""
    started = time.monotonic()

    try:
        yield
    finally:
        elapsed_seconds = time.monotonic() - started
        duration = _format_elapsed_time(elapsed_seconds)
        print(f"[Elapsed: {duration}]", flush=True)


def _format_elapsed_time(elapsed_seconds: float) -> str:
    if elapsed_seconds < 1:
        milliseconds = int(elapsed_seconds * 1000)
        return f"{milliseconds}ms"

    whole_seconds = int(elapsed_seconds)
    minutes, seconds = divmod(whole_seconds, 60)

    if minutes:
        return f"{minutes}m {seconds}s"

    return f"{seconds}s"


def print_suite_title(
    title: str,
) -> None:
    """Print a suite title."""
    print()
    print("-" * 30)
    if title:
        print(title)
    print(flush=True)


def print_message(*args: object) -> None:
    """Print a message."""
    print(*args, flush=True)


def print_success(*args: object) -> None:
    """Print a success message."""
    _print_colored(_GREEN, "✓ ", *args)


def print_failure(*args: object) -> None:
    """Print a failure message."""
    _print_colored(_RED, "x ", *args)


def print_disabled(*args: object) -> None:
    """Print a skipped message."""
    _print_colored(_GREY, *args)


def print_caution(*args: object) -> None:
    """Print a caution message."""
    _print_colored(_YELLOW, *args)


def _print_colored(color: str, *args: object) -> None:
    colored_args = [
        f"{color}{_strip_terminal_controls(str(arg))}{_RESET}" for arg in args
    ]
    print(*colored_args, flush=True)


# The order matters.
# Removing complete sequences first discards their payloads,
# such as the hidden URL in a terminal hyperlink.
# The second pass removes leftover control characters,
# including bare carriage returns, backspaces, and bells.
# For example, "\x1b[31mFirst\x1b[0m\r\nSecond\x07" becomes "First\nSecond"
# (before an agent-specific terminal helper applies its own color).
def _strip_terminal_controls(
    value: str,
) -> str:
    """Strip terminal controls while preserving LF and CRLF line breaks."""
    value = value.replace("\r\n", "\n")
    value = _TERMINAL_SEQUENCES.sub("", value)
    value = _TERMINAL_CONTROLS.sub("", value)
    return value
