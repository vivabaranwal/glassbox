"""
api/routes.py
────────────────────────────────────────────────────────────────────────────
Glass-Box | FastAPI Route Definitions
Exposes:
  POST /analyze          — Trigger full multi-agent analysis
  GET  /stream/{query}   — Server-Sent Events stream of agent logs
"""

from __future__ import annotations

import json
import asyncio
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from ai.graph.workflow import run_analysis
from backend.core.sse_logger import get_event_log

router = APIRouter(prefix="/api/v1", tags=["Glass-Box"])


class AnalysisRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=100,
                       description="Fuzzy company name or NSE ticker, e.g. 'Tata'")


class AnalysisResponse(BaseModel):
    status:         str
    ticker:         str | None
    confidence:     float | None
    recommendation: str | None
    report:         dict
    event_log:      list[dict]


@router.post("/analyze", response_model=AnalysisResponse)
async def analyze(req: AnalysisRequest):
    """
    Trigger the Glass-Box multi-agent financial research workflow.
    Returns the full synthesis report and SSE event log.
    """
    try:
        # Run the synchronous workflow in a thread pool so we don't block the event loop
        loop = asyncio.get_event_loop()
        state = await loop.run_in_executor(None, run_analysis, req.query)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

    return AnalysisResponse(
        status         = "ok" if not state.get("ctx_error") else "error",
        ticker         = state.get("ticker"),
        confidence     = state.get("confidence_score"),
        recommendation = state.get("recommendation"),
        report         = state.get("synthesis_report", {}),
        event_log      = get_event_log(),
    )


@router.get("/stream/{query}")
async def stream_analysis(query: str):
    """
    SSE endpoint: streams agent events as they are emitted.
    Connect with EventSource in the browser for real-time transparency.
    """
    async def event_generator():
        loop = asyncio.get_event_loop()
        # Run workflow in background thread
        state = await loop.run_in_executor(None, run_analysis, query)
        for event in get_event_log():
            yield f"data: {json.dumps(event)}\n\n"
            await asyncio.sleep(0.01)
        yield "data: [DONE]\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")
