# Glass-Box: Transparent Financial AI

Autonomous multi-agent financial research system for retail investors.

## 🏗️ Architecture

The project is organized into three main pillars:

- **`/ai`**: The core intelligence layer.
  - `agents/`: Specialized agents (Context, Quant, Sentiment, Synthesis).
  - `graph/`: LangGraph-style workflow orchestration and parallel execution logic.
- **`/backend`**: The infrastructure and data layer.
  - `api/`: FastAPI endpoints for analysis and real-time SSE streaming.
  - `core/`: Transparency layer and logging utilities.
  - `repositories/`: Data access abstractions for market data.
  - `schemas/`: Shared state definitions.
- **`/frontend`**: (WIP) Modern web interface for visual research.

## 🚀 Getting Started

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run CLI Mock
```bash
python run.py tata
```

### 3. Run API Server
```bash
uvicorn backend.api.main:app --reload
```

## 🧠 Why Glass-Box?
Most AI financial tools are "Black Boxes." Glass-Box solves this by providing a real-time, auditable event log of every agent's thought process, data sources, and confidence scoring logic.
