"""
agents/context_extractor.py
────────────────────────────────────────────────────────────────────────────
Glass-Box | Context Extractor Agent
Role: Resolves fuzzy / abbreviated company names into precise NSE tickers
      via a simulated LLM look-up with a curated in-memory knowledge base.
"""

from __future__ import annotations

import time
import random
from typing import Optional
from backend.schemas.graph_state import GraphState
from backend.core.sse_logger import sse_log, Channel

# ── Simulated LLM knowledge-base ─────────────────────────────────────────────
_TICKER_KNOWLEDGE_BASE: dict[str, dict] = {
    "tata":         {"ticker": "TATASTEEL",   "full_name": "Tata Steel Ltd",           "exchange": "NSE", "sector": "Metals"},
    "tata steel":   {"ticker": "TATASTEEL",   "full_name": "Tata Steel Ltd",           "exchange": "NSE", "sector": "Metals"},
    "tcs":          {"ticker": "TCS",         "full_name": "Tata Consultancy Services","exchange": "NSE", "sector": "IT"},
    "tata motors":  {"ticker": "TATAMOTORS",  "full_name": "Tata Motors Ltd",          "exchange": "NSE", "sector": "Auto"},
    "reliance":     {"ticker": "RELIANCE",    "full_name": "Reliance Industries Ltd",  "exchange": "NSE", "sector": "Energy"},
    "ril":          {"ticker": "RELIANCE",    "full_name": "Reliance Industries Ltd",  "exchange": "NSE", "sector": "Energy"},
    "infosys":      {"ticker": "INFY",        "full_name": "Infosys Ltd",              "exchange": "NSE", "sector": "IT"},
    "infy":         {"ticker": "INFY",        "full_name": "Infosys Ltd",              "exchange": "NSE", "sector": "IT"},
    "hdfc":         {"ticker": "HDFCBANK",    "full_name": "HDFC Bank Ltd",            "exchange": "NSE", "sector": "Banking"},
    "hdfc bank":    {"ticker": "HDFCBANK",    "full_name": "HDFC Bank Ltd",            "exchange": "NSE", "sector": "Banking"},
    "wipro":        {"ticker": "WIPRO",       "full_name": "Wipro Ltd",                "exchange": "NSE", "sector": "IT"},
    "sbi":          {"ticker": "SBIN",        "full_name": "State Bank of India",      "exchange": "NSE", "sector": "Banking"},
    "state bank":   {"ticker": "SBIN",        "full_name": "State Bank of India",      "exchange": "NSE", "sector": "Banking"},
    "bajaj":        {"ticker": "BAJFINANCE",  "full_name": "Bajaj Finance Ltd",        "exchange": "NSE", "sector": "NBFC"},
    "airtel":       {"ticker": "BHARTIARTL",  "full_name": "Bharti Airtel Ltd",        "exchange": "NSE", "sector": "Telecom"},
    "ongc":         {"ticker": "ONGC",        "full_name": "ONGC Ltd",                 "exchange": "NSE", "sector": "Energy"},
}


def _simulated_llm_resolve(query: str) -> Optional[dict]:
    """
    Simulates an LLM API call (e.g. Gemini / GPT-4) that returns structured
    ticker metadata given a fuzzy company name.
    Latency is mocked at 80–150 ms.
    """
    time.sleep(random.uniform(0.08, 0.15))          # simulate network latency
    key = query.strip().lower()
    return _TICKER_KNOWLEDGE_BASE.get(key)


def run_context_extractor(state: GraphState) -> GraphState:
    """
    Node function consumed by the LangGraph StateGraph.

    Input  state keys: raw_query
    Output state keys: ticker, company_meta, ctx_error (on failure)
    """
    raw = state.get("raw_query", "")
    sse_log(Channel.CTX, f"Received raw query: '{raw}'")
    sse_log(Channel.CTX, "Dispatching fuzzy-match to simulated LLM resolver …")

    result = _simulated_llm_resolve(raw)

    if result is None:
        sse_log(Channel.CTX, f"⚠  No ticker found for '{raw}'. Raising ctx_error.", level="WARN")
        return {**state, "ctx_error": f"Could not resolve '{raw}' to a known NSE ticker."}

    sse_log(Channel.CTX, f"✔  Resolved → {result['ticker']} | {result['full_name']} | {result['sector']}")
    return {
        **state,
        "ticker":       result["ticker"],
        "company_meta": result,
        "ctx_error":    None,
    }
