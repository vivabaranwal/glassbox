"""
api/main.py
────────────────────────────────────────────────────────────────────────────
Glass-Box | FastAPI Application Entry Point
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from backend.api.routes import router

app = FastAPI(
    title       = "Glass-Box Financial Research API",
    description = "Autonomous multi-agent financial research system for retail investors.",
    version     = "1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins  = ["*"],
    allow_methods  = ["*"],
    allow_headers  = ["*"],
)

app.include_router(router)


@app.get("/health")
def health():
    return {"status": "healthy", "service": "glass-box"}
