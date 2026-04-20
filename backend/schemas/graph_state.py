"""
schemas/graph_state.py
────────────────────────────────────────────────────────────────────────────
Glass-Box | Workflow State Schema
Defines the typed shared state object that flows through every node in the
LangGraph-style StateGraph. Using TypedDict for compatibility with LangGraph's
state-reducer pattern; Pydantic validation applied at API boundaries.
"""

from __future__ import annotations
from typing import Any, Optional
from typing_extensions import TypedDict


class GraphState(TypedDict, total=False):
    # ── Input ────────────────────────────────────────────────────────────────
    raw_query:           str            # Fuzzy company name from user

    # ── Context Extractor outputs ────────────────────────────────────────────
    ticker:              Optional[str]  # Resolved NSE ticker symbol
    company_meta:        dict           # {full_name, sector, exchange, …}
    ctx_error:           Optional[str]  # Error message if resolution fails

    # ── Quant Gatherer outputs ───────────────────────────────────────────────
    quant_data:          Optional[dict] # OHLCV + volume stats
    anomaly_flags:       list[dict]     # List of detected anomalies

    # ── Sentiment Analyst outputs ────────────────────────────────────────────
    sentiment_scores:    list[dict]     # Per-headline scored objects
    composite_sentiment: float          # Aggregate sentiment [-1.0, 1.0]
    sentiment_label:     str            # BULLISH | BEARISH | NEUTRAL

    # ── Master Synthesizer outputs ───────────────────────────────────────────
    confidence_score:    float          # Composite confidence [0, 100]
    recommendation:      str            # BUY | SELL | HOLD | …
    synthesis_report:    dict           # Full structured output
