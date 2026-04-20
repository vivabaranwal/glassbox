"""
run.py
────────────────────────────────────────────────────────────────────────────
Glass-Box | CLI Mock Execution Entry Point

Usage:
    python run.py [company_query]
    python run.py tata
    python run.py reliance
    python run.py sbi
"""

import sys
import os

# ── Ensure project root is on sys.path ───────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ai.graph.workflow import run_analysis
from backend.core.sse_logger import get_event_log


DEMO_QUERIES = ["tata", "reliance", "sbi", "infosys", "hdfc"]


def main():
    query = " ".join(sys.argv[1:]).strip() if len(sys.argv) > 1 else "tata"
    print(f"\n  Glass-Box Multi-Agent Financial Research System")
    print(f"  Mock Execution  |  Query: '{query}'\n")

    final_state = run_analysis(query)

    # ── Export final state for inspection ────────────────────────────────────
    import json
    report = final_state.get("synthesis_report", {})
    if report:
        out_path = os.path.join(os.path.dirname(__file__), "run_output.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump({
                "query":      query,
                "report":     report,
                "event_log":  get_event_log(),
            }, f, indent=2, default=str)
        print(f"\n  ✔  Full run output saved → {out_path}")


if __name__ == "__main__":
    main()
