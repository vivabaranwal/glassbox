"""
repositories/market_data.py
────────────────────────────────────────────────────────────────────────────
Glass-Box | Market Data Repository (Clean Architecture Data Layer)
In production: swap _fetch_* methods with real NSE/BSE/Yahoo Finance API calls.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional


class MarketDataRepository(ABC):
    """Abstract base class for market data I/O."""

    @abstractmethod
    def get_ohlcv(self, ticker: str, days: int = 30) -> dict:
        ...

    @abstractmethod
    def get_news_headlines(self, ticker: str, limit: int = 5) -> list[dict]:
        ...

    @abstractmethod
    def resolve_ticker(self, company_name: str) -> Optional[str]:
        ...


class SimulatedMarketDataRepository(MarketDataRepository):
    """
    Simulated implementation for local development / hackathon demos.
    Swap with NseRepository or YahooFinanceRepository for production.
    """

    def get_ohlcv(self, ticker: str, days: int = 30) -> dict:
        import random
        base = 500.0
        return {
            "ticker": ticker,
            "days":   days,
            "data": [
                {
                    "date":   f"2026-03-{i+1:02d}",
                    "open":   round(base * random.uniform(0.97, 1.03), 2),
                    "high":   round(base * random.uniform(1.00, 1.05), 2),
                    "low":    round(base * random.uniform(0.95, 1.00), 2),
                    "close":  round(base * random.uniform(0.97, 1.03), 2),
                    "volume": random.randint(500_000, 5_000_000),
                }
                for i in range(days)
            ],
        }

    def get_news_headlines(self, ticker: str, limit: int = 5) -> list[dict]:
        return []   # Delegated to sentiment_analyst simulation

    def resolve_ticker(self, company_name: str) -> Optional[str]:
        return None  # Delegated to context_extractor LLM simulation
