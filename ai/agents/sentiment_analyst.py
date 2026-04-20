"""
agents/sentiment_analyst.py
────────────────────────────────────────────────────────────────────────────
Glass-Box | Sentiment Analyst Agent
Role: Scrapes (simulated) financial news headlines for the resolved ticker
      and scores each headline on a scale of -1.0 (Bearish) to +1.0 (Bullish)
      using a rule-based sentiment engine backed by a financial lexicon.
"""

from __future__ import annotations

import time
import random
from datetime import datetime, timedelta
from backend.schemas.graph_state import GraphState
from backend.core.sse_logger import sse_log, Channel


# ── Financial sentiment lexicon ───────────────────────────────────────────────
_BULLISH_SIGNALS = [
    "beats", "record", "profit", "surge", "buyback", "dividend", "upgrade",
    "growth", "wins contract", "expansion", "strong", "outperform", "rally",
    "acquisition", "partnership", "ipo", "raises guidance",
]

_BEARISH_SIGNALS = [
    "misses", "decline", "loss", "downgrade", "recall", "probe", "fine",
    "layoffs", "exits", "writedown", "debt", "deficit", "weak", "falls",
    "regulatory action", "fraud", "default", "margin pressure",
]


# ── Mock headline corpus (ticker-agnostic, topic-matched at runtime) ──────────
_HEADLINE_TEMPLATES = [
    "{company} Q4 earnings beat analyst expectations by 12%; stock rallies",
    "{company} reports record operating profit for FY26",
    "{company} wins ₹4,200 Cr government infrastructure contract",
    "{company} announces 5% dividend increase and ₹2,000 Cr buyback",
    "{company} faces regulatory probe by SEBI over insider trading allegations",
    "{company} Q3 revenue misses estimates; management cuts FY26 guidance",
    "{company} plans $500M expansion into Southeast Asian markets",
    "{company} under margin pressure as input costs surge 18% YoY",
    "{company} signs strategic partnership with global Fortune 500 firm",
    "{company} debt levels raise red flags; rating agency puts on watch",
    "Analysts upgrade {company} to 'BUY' citing strong sector tailwinds",
    "{company} faces class-action lawsuit from institutional investors",
]


def _fetch_headlines(ticker: str, company_name: str, n: int = 5) -> list[dict]:
    """Simulate a news API call (e.g. NewsAPI / Refinitiv) with latency."""
    time.sleep(random.uniform(0.12, 0.22))
    selected = random.sample(_HEADLINE_TEMPLATES, min(n, len(_HEADLINE_TEMPLATES)))
    now = datetime.utcnow()
    return [
        {
            "headline":  t.format(company=company_name),
            "source":    random.choice(["Economic Times", "Bloomberg Quint", "Moneycontrol", "Reuters India"]),
            "published": (now - timedelta(hours=random.randint(1, 36))).isoformat() + "Z",
        }
        for t in selected
    ]


def _score_headline(headline: str) -> float:
    """
    Rule-based sentiment scorer using the financial lexicon.
    Returns a score in [-1.0, 1.0].
    """
    text = headline.lower()
    bull_hits = sum(1 for kw in _BULLISH_SIGNALS if kw in text)
    bear_hits = sum(1 for kw in _BEARISH_SIGNALS if kw in text)

    raw = (bull_hits - bear_hits) / max(bull_hits + bear_hits, 1)
    # Add small gaussian noise to simulate model uncertainty
    noise = random.gauss(0, 0.05)
    return round(max(-1.0, min(1.0, raw + noise)), 4)


def run_sentiment_analyst(state: GraphState) -> GraphState:
    """
    Node function consumed by the LangGraph StateGraph (runs in parallel with Quant).

    Input  state keys: ticker, company_meta
    Output state keys: sentiment_scores, composite_sentiment
    """
    ticker = state.get("ticker")
    meta   = state.get("company_meta", {})
    name   = meta.get("full_name", ticker or "Unknown")

    if not ticker:
        sse_log(Channel.SNT, "⚠  No ticker in state — skipping sentiment analysis.", level="WARN")
        return {**state, "sentiment_scores": [], "composite_sentiment": 0.0}

    sse_log(Channel.SNT, f"Fetching news headlines for '{name}' ({ticker}) …")
    headlines = _fetch_headlines(ticker, name)

    scored = []
    for item in headlines:
        score = _score_headline(item["headline"])
        label = "🟢 BULLISH" if score > 0.15 else ("🔴 BEARISH" if score < -0.15 else "⚪ NEUTRAL")
        sse_log(Channel.SNT, f"  [{score:+.4f}] {label}  ─  \"{item['headline'][:70]}…\"")
        scored.append({**item, "score": score, "label": label.split()[1]})

    scores = [s["score"] for s in scored]
    composite = round(sum(scores) / len(scores), 4) if scores else 0.0
    composite_label = "BULLISH" if composite > 0.1 else ("BEARISH" if composite < -0.1 else "NEUTRAL")

    sse_log(Channel.SNT, f"  ── Composite Sentiment = {composite:+.4f} → {composite_label}")

    return {
        **state,
        "sentiment_scores":    scored,
        "composite_sentiment": composite,
        "sentiment_label":     composite_label,
    }
