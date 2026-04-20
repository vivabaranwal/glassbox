"""
agents/quant_gatherer.py
────────────────────────────────────────────────────────────────────────────
Glass-Box | Quantitative Gatherer Agent
Role: Fetches simulated OHLCV data and applies rule-based anomaly detection.
      Flags VOLUME_SHOCK when today's volume > 2.0× the 30-day moving average.
"""

from __future__ import annotations

import time
import random
from datetime import datetime, timedelta
from typing import Optional
from backend.schemas.graph_state import GraphState
from backend.core.sse_logger import sse_log, Channel


# ── Simulated market data repository ─────────────────────────────────────────
_MOCK_PRICES: dict[str, dict] = {
    "TATASTEEL":  {"ltp": 142.30, "open": 138.50, "high": 145.00, "low": 137.00},
    "TCS":        {"ltp": 3521.00, "open": 3510.00, "high": 3545.00, "low": 3498.00},
    "TATAMOTORS": {"ltp": 850.45, "open": 842.00, "high": 858.00, "low": 840.00},
    "RELIANCE":   {"ltp": 2985.10, "open": 2970.00, "high": 3001.00, "low": 2965.00},
    "INFY":       {"ltp": 1478.60, "open": 1465.00, "high": 1492.00, "low": 1462.00},
    "HDFCBANK":   {"ltp": 1655.20, "open": 1648.00, "high": 1670.00, "low": 1643.00},
    "WIPRO":      {"ltp": 467.80, "open": 462.00, "high": 472.00, "low": 459.00},
    "SBIN":       {"ltp": 782.50, "open": 778.00, "high": 790.00, "low": 775.00},
    "BAJFINANCE": {"ltp": 6845.00, "open": 6800.00, "high": 6910.00, "low": 6790.00},
    "BHARTIARTL": {"ltp": 1320.00, "open": 1310.00, "high": 1335.00, "low": 1305.00},
    "ONGC":       {"ltp": 265.80, "open": 260.00, "high": 270.00, "low": 258.00},
}


def _generate_volume_series(base_volume: int, days: int = 30) -> list[int]:
    """Generate a synthetic 30-day volume history with realistic noise."""
    return [int(base_volume * random.uniform(0.6, 1.4)) for _ in range(days)]


def detect_volume_anomaly(today_volume: int, historical_volumes: list[int]) -> tuple[bool, float, str]:
    """
    Core anomaly detection function.

    Returns:
        (is_anomaly, ratio, flag_label)
    """
    avg_volume = sum(historical_volumes) / len(historical_volumes)
    ratio = today_volume / avg_volume if avg_volume > 0 else 0.0
    is_anomaly = ratio > 2.0
    flag = "VOLUME_SHOCK" if is_anomaly else "NORMAL"
    return is_anomaly, round(ratio, 4), flag


def _fetch_quant_data(ticker: str) -> dict:
    """Simulate an exchange API call (NSE / Alpha Vantage) with latency."""
    time.sleep(random.uniform(0.10, 0.20))

    price_data = _MOCK_PRICES.get(ticker, {"ltp": 100.0, "open": 99.0, "high": 102.0, "low": 98.0})
    base_vol = random.randint(1_000_000, 10_000_000)

    # Occasionally inject a volume shock for demo purposes
    shock_probability = 0.40
    today_vol_multiplier = random.uniform(2.1, 4.5) if random.random() < shock_probability else random.uniform(0.7, 1.5)
    today_volume = int(base_vol * today_vol_multiplier)

    historical = _generate_volume_series(base_vol)
    return {
        "price":          price_data,
        "today_volume":   today_volume,
        "historical_vol": historical,
        "data_timestamp": datetime.utcnow().isoformat() + "Z",
    }


def run_quant_gatherer(state: GraphState) -> GraphState:
    """
    Node function consumed by the LangGraph StateGraph (runs in parallel with Sentiment).

    Input  state keys: ticker
    Output state keys: quant_data, anomaly_flags
    """
    ticker = state.get("ticker")
    if not ticker:
        sse_log(Channel.QNT, "⚠  No ticker in state — skipping quant analysis.", level="WARN")
        return {**state, "quant_data": None, "anomaly_flags": []}

    sse_log(Channel.QNT, f"Fetching OHLCV data for {ticker} from simulated exchange API …")
    raw = _fetch_quant_data(ticker)

    price = raw["price"]
    sse_log(Channel.QNT, f"  LTP={price['ltp']}  Open={price['open']}  High={price['high']}  Low={price['low']}")
    sse_log(Channel.QNT, f"  Today Volume = {raw['today_volume']:,}")

    is_anomaly, ratio, flag = detect_volume_anomaly(raw["today_volume"], raw["historical_vol"])
    avg_vol = sum(raw["historical_vol"]) / len(raw["historical_vol"])

    sse_log(Channel.QNT, f"  30-Day Avg Volume = {avg_vol:,.0f}")
    sse_log(Channel.QNT, f"  Volume Ratio = {ratio}×  →  Flag: [{flag}]")

    if is_anomaly:
        sse_log(Channel.QNT, f"🚨 ANOMALY DETECTED: {flag} — ratio {ratio}× exceeds 2.0× threshold!", level="ALERT")

    anomaly_flags = [{"flag": flag, "ratio": ratio, "threshold": 2.0}] if is_anomaly else []

    return {
        **state,
        "quant_data":    {
            "ticker":          ticker,
            "price":           price,
            "today_volume":    raw["today_volume"],
            "avg_30d_volume":  round(avg_vol),
            "volume_ratio":    ratio,
            "data_timestamp":  raw["data_timestamp"],
        },
        "anomaly_flags": anomaly_flags,
    }
