"""
core/sse_logger.py
--------------------------------------------------------------------------------
Glass-Box | Transparency Layer -- Simulated SSE Console Logger
Prints timestamped, color-coded agent events to stdout.
Each channel maps to a distinct ANSI color so engineers can visually track
which agent is emitting logs in real-time.

In production this module would push events to a FastAPI StreamingResponse
(text/event-stream) so the UI can render them live. The signature is kept
identical so the swap is a one-liner.
"""

from __future__ import annotations

import sys
import io

# Force UTF-8 output on Windows to handle Unicode characters
if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
from datetime import datetime, timezone
from enum import Enum


# ── ANSI color codes ──────────────────────────────────────────────────────────
class ANSI:
    RESET   = "\033[0m"
    BOLD    = "\033[1m"
    # Agent colors
    PURPLE  = "\033[95m"    # [CTX] Context Extractor
    TEAL    = "\033[96m"    # [QNT] Quant Gatherer
    YELLOW  = "\033[93m"    # [SNT] Sentiment Analyst
    GREEN   = "\033[92m"    # [SYN] Master Synthesizer
    RED     = "\033[91m"    # [ERR] / ALERT
    BLUE    = "\033[94m"    # [WRK] Workflow / Orchestrator
    DIM     = "\033[2m"


# ── Channel definitions ───────────────────────────────────────────────────────
class Channel(str, Enum):
    CTX = "CTX"   # Context Extractor
    QNT = "QNT"   # Quant Gatherer
    SNT = "SNT"   # Sentiment Analyst
    SYN = "SYN"   # Master Synthesizer
    WRK = "WRK"   # Workflow Orchestrator


_CHANNEL_STYLE: dict[Channel, tuple[str, str]] = {
    Channel.CTX: (ANSI.PURPLE, "Context Extractor"),
    Channel.QNT: (ANSI.TEAL,   "Quant Gatherer   "),
    Channel.SNT: (ANSI.YELLOW, "Sentiment Analyst"),
    Channel.SYN: (ANSI.GREEN,  "Master Synthesizer"),
    Channel.WRK: (ANSI.BLUE,   "Workflow         "),
}

_LEVEL_COLOR: dict[str, str] = {
    "INFO":  "",
    "WARN":  ANSI.YELLOW,
    "ALERT": ANSI.RED,
    "DEBUG": ANSI.DIM,
}

# ── Global event log (in-memory SSE buffer) ───────────────────────────────────
_event_log: list[dict] = []


def sse_log(channel: Channel, message: str, level: str = "INFO") -> None:
    """
    Emit a structured SSE-style log event to stdout.

    In a real deployment this would be:
        await queue.put(f"data: {json.dumps(event)}\\n\\n")
    """
    now       = datetime.now(timezone.utc)
    timestamp = now.strftime("%H:%M:%S.%f")[:-3]   # HH:MM:SS.mmm
    color, label = _CHANNEL_STYLE[channel]
    level_color  = _LEVEL_COLOR.get(level, "")

    # Build the SSE-style structured event
    event = {
        "id":        len(_event_log) + 1,
        "timestamp": now.isoformat(),
        "channel":   channel.value,
        "level":     level,
        "message":   message,
    }
    _event_log.append(event)

    # ── Console output (ANSI-colored) ──────────────────────────────────────
    tag   = f"{color}{ANSI.BOLD}[{channel.value}]{ANSI.RESET}"
    ts    = f"{ANSI.DIM}{timestamp}{ANSI.RESET}"
    agent = f"{color}{label}{ANSI.RESET}"
    msg   = f"{level_color}{message}{ANSI.RESET}"

    print(f"  {ts}  {tag}  {agent}  │  {msg}", flush=True)


def sse_separator(title: str = "") -> None:
    """Print a visual separator to the console."""
    width = 90
    if title:
        pad   = (width - len(title) - 4) // 2
        line  = f"{ANSI.DIM}{'-' * pad}  {ANSI.BOLD}{title}{ANSI.RESET}{ANSI.DIM}  {'-' * pad}{ANSI.RESET}"
    else:
        line  = f"{ANSI.DIM}{'-' * width}{ANSI.RESET}"
    print(line, flush=True)


def get_event_log() -> list[dict]:
    """Return the full in-memory SSE event log (for export)."""
    return list(_event_log)
