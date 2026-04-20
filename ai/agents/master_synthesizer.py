"""
agents/master_synthesizer.py
────────────────────────────────────────────────────────────────────────────
Glass-Box | Master Synthesizer Agent
Role: Fuses outputs from the Quant and Sentiment agents, then computes a
      multi-dimensional Confidence Score (0–100) based on:
        • Signal Agreement  — Quant and Sentiment point in the same direction
        • Data Freshness    — How recent is the data (penalty for stale data)
        • Anomaly Severity  — Volume shocks amplify or dampen conviction
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from backend.schemas.graph_state import GraphState
from backend.core.sse_logger import sse_log, Channel


# ── Confidence scoring weights ────────────────────────────────────────────────
W_SIGNAL_AGREE  = 0.45   # agreement between quant momentum and sentiment
W_DATA_FRESH    = 0.30   # freshness of the underlying data
W_ANOMALY       = 0.25   # presence of structural anomalies (volume shock)


def _signal_agreement_score(quant_data: dict | None, sentiment: float) -> float:
    """
    Measures directional agreement between price momentum and sentiment.
    Returns score in [0.0, 1.0].
    """
    if not quant_data:
        return 0.5  # neutral if no quant data

    ltp  = quant_data["price"].get("ltp", 0)
    open_ = quant_data["price"].get("open", ltp)
    price_momentum = (ltp - open_) / open_ if open_ else 0.0  # intraday % move

    # Both bullish → high agreement
    if price_momentum > 0 and sentiment > 0:
        return min(1.0, 0.6 + abs(price_momentum) * 5 + abs(sentiment) * 0.3)
    # Both bearish → moderate agreement (bearish agreement is also signal)
    if price_momentum < 0 and sentiment < 0:
        return min(1.0, 0.5 + abs(price_momentum) * 3 + abs(sentiment) * 0.2)
    # Divergence → low agreement
    divergence = abs(price_momentum - sentiment)
    return max(0.0, 0.4 - divergence * 0.5)


def _data_freshness_score(quant_data: dict | None) -> float:
    """
    Computes a freshness score in [0.0, 1.0] based on data timestamp age.
    Penalizes data older than 30 minutes proportionally.
    """
    if not quant_data or not quant_data.get("data_timestamp"):
        return 0.5

    try:
        ts = datetime.fromisoformat(quant_data["data_timestamp"].replace("Z", "+00:00"))
        age_minutes = (datetime.now(timezone.utc) - ts).total_seconds() / 60
        # Linear decay: 0 min → 1.0, 30 min → 0.5, 60 min → 0.0
        return max(0.0, 1.0 - (age_minutes / 60))
    except Exception:
        return 0.5


def _anomaly_score(anomaly_flags: list[dict]) -> float:
    """
    Converts anomaly flags into a confidence amplifier.
    VOLUME_SHOCK with high ratio → elevates conviction (either direction).
    """
    if not anomaly_flags:
        return 0.5   # no anomaly → neutral contribution

    max_ratio = max(f.get("ratio", 1.0) for f in anomaly_flags)
    # A 3× shock → score 0.85; 5× shock → 1.0 (capped)
    return min(1.0, 0.5 + (max_ratio - 2.0) * 0.175)


def _build_recommendation(confidence: float, sentiment_label: str, anomaly_flags: list) -> str:
    """Derive a plain-English recommendation from the fused signals."""
    has_shock = any(f.get("flag") == "VOLUME_SHOCK" for f in anomaly_flags)
    shock_note = " (backed by VOLUME_SHOCK)" if has_shock else ""

    if confidence >= 75 and sentiment_label == "BULLISH":
        return f"STRONG_BUY{shock_note}"
    if confidence >= 60 and sentiment_label == "BULLISH":
        return f"BUY{shock_note}"
    if confidence >= 75 and sentiment_label == "BEARISH":
        return f"STRONG_SELL{shock_note}"
    if confidence >= 60 and sentiment_label == "BEARISH":
        return f"SELL{shock_note}"
    return "HOLD — insufficient signal clarity"


def run_master_synthesizer(state: GraphState) -> GraphState:
    """
    Node function consumed by the LangGraph StateGraph (terminal node).

    Input  state keys: quant_data, anomaly_flags, composite_sentiment, sentiment_label
    Output state keys: confidence_score, recommendation, synthesis_report
    """
    time.sleep(0.05)   # brief processing pause

    quant_data      = state.get("quant_data")
    anomaly_flags   = state.get("anomaly_flags", [])
    sentiment       = state.get("composite_sentiment", 0.0)
    sentiment_label = state.get("sentiment_label", "NEUTRAL")
    ticker          = state.get("ticker", "UNKNOWN")
    meta            = state.get("company_meta", {})

    sse_log(Channel.SYN, f"Synthesizing signals for {ticker} …")

    # ── Compute sub-scores ──────────────────────────────────────────────────
    agree_score   = _signal_agreement_score(quant_data, sentiment)
    fresh_score   = _data_freshness_score(quant_data)
    anomaly_score = _anomaly_score(anomaly_flags)

    sse_log(Channel.SYN, f"  Signal Agreement Score : {agree_score:.4f}  (weight {W_SIGNAL_AGREE})")
    sse_log(Channel.SYN, f"  Data Freshness Score   : {fresh_score:.4f}  (weight {W_DATA_FRESH})")
    sse_log(Channel.SYN, f"  Anomaly Severity Score : {anomaly_score:.4f}  (weight {W_ANOMALY})")

    # ── Weighted composite → 0-100 confidence ──────────────────────────────
    raw_confidence = (
        agree_score   * W_SIGNAL_AGREE +
        fresh_score   * W_DATA_FRESH   +
        anomaly_score * W_ANOMALY
    )
    confidence_score = round(raw_confidence * 100, 2)

    recommendation = _build_recommendation(confidence_score, sentiment_label, anomaly_flags)

    sse_log(Channel.SYN, f"  ── CONFIDENCE SCORE : {confidence_score}/100")
    sse_log(Channel.SYN, f"  ── RECOMMENDATION   : {recommendation}")

    synthesis_report = {
        "ticker":            ticker,
        "company":           meta.get("full_name", ticker),
        "sector":            meta.get("sector", "N/A"),
        "confidence_score":  confidence_score,
        "recommendation":    recommendation,
        "sentiment_label":   sentiment_label,
        "composite_sentiment": sentiment,
        "anomaly_flags":     anomaly_flags,
        "sub_scores": {
            "signal_agreement": round(agree_score, 4),
            "data_freshness":   round(fresh_score, 4),
            "anomaly_severity": round(anomaly_score, 4),
        },
        "weights": {
            "signal_agreement": W_SIGNAL_AGREE,
            "data_freshness":   W_DATA_FRESH,
            "anomaly_severity": W_ANOMALY,
        },
        "generated_at": datetime.utcnow().isoformat() + "Z",
    }

    return {
        **state,
        "confidence_score":  confidence_score,
        "recommendation":    recommendation,
        "synthesis_report":  synthesis_report,
    }
