"""
graph/workflow.py
────────────────────────────────────────────────────────────────────────────
Glass-Box | LangGraph-Style StateGraph Workflow Orchestrator

Graph Topology:
  ┌─────────────────────────────────────────────────────────┐
  │  START  →  [CTX] context_extractor                      │
  │                    │                                     │
  │            ┌───────┴───────┐   (parallel fan-out)        │
  │            ▼               ▼                             │
  │  [QNT] quant_gatherer   [SNT] sentiment_analyst          │
  │            │               │                             │
  │            └───────┬───────┘   (join / fan-in)           │
  │                    ▼                                     │
  │         [SYN] master_synthesizer  →  END                 │
  └─────────────────────────────────────────────────────────┘

This module does NOT depend on the actual langgraph library — it implements
the same StateGraph contract using pure Python so the codebase is zero-
dependency for demo purposes, while being fully swappable with real LangGraph.
"""

from __future__ import annotations

import sys
import json
import time
import threading
from typing import Callable, Optional
from datetime import datetime, timezone

from backend.schemas.graph_state import GraphState
from ai.agents.context_extractor  import run_context_extractor
from ai.agents.quant_gatherer     import run_quant_gatherer
from ai.agents.sentiment_analyst  import run_sentiment_analyst
from ai.agents.master_synthesizer import run_master_synthesizer
from backend.core.sse_logger import sse_log, sse_separator, get_event_log, Channel


# ══════════════════════════════════════════════════════════════════════════════
# Minimal LangGraph-compatible StateGraph implementation
# ══════════════════════════════════════════════════════════════════════════════

class StateGraph:
    """
    Lightweight, LangGraph-compatible StateGraph.
    Supports add_node(), add_edge(), add_parallel_edges(), compile().
    """

    def __init__(self, state_schema: type):
        self.state_schema = state_schema
        self._nodes:  dict[str, Callable]   = {}
        self._edges:  dict[str, list[str]]  = {}  # source → [targets]
        self._entry:  Optional[str]          = None
        self._finish: Optional[str]          = None

    def set_entry_point(self, node: str) -> "StateGraph":
        self._entry = node
        return self

    def set_finish_point(self, node: str) -> "StateGraph":
        self._finish = node
        return self

    def add_node(self, name: str, fn: Callable) -> "StateGraph":
        self._nodes[name] = fn
        return self

    def add_edge(self, src: str, dst: str) -> "StateGraph":
        self._edges.setdefault(src, []).append(dst)
        return self

    def add_parallel_edges(self, src: str, targets: list[str]) -> "StateGraph":
        """Fan-out: src → [t1, t2] run in parallel."""
        self._edges[src] = targets
        return self

    def compile(self) -> "CompiledGraph":
        return CompiledGraph(self)


class CompiledGraph:
    """Executes the compiled StateGraph with parallel fan-out support."""

    def __init__(self, graph: StateGraph):
        self.graph = graph

    def invoke(self, initial_state: GraphState) -> GraphState:
        state = dict(initial_state)
        node  = self.graph._entry

        while node and node != self.graph._finish:
            # ── Always run the current node first ──────────────────────────
            fn = self.graph._nodes.get(node)
            if fn:
                sse_log(Channel.WRK, f"Executing node -> [{node}]")
                state = fn(state)

            targets = self.graph._edges.get(node, [])

            if len(targets) > 1:
                # ── Parallel fan-out ───────────────────────────────────────
                sse_log(Channel.WRK, f"Parallel fan-out -> {targets}")
                results: dict[str, GraphState] = {}

                def _run(name: str, s: GraphState) -> None:
                    results[name] = self.graph._nodes[name](s)

                threads = [
                    threading.Thread(target=_run, args=(t, state), daemon=True)
                    for t in targets
                ]
                for th in threads:
                    th.start()
                for th in threads:
                    th.join()

                # ── Merge parallel results (last write wins per key) ────────
                for partial in results.values():
                    state.update(partial)

                # After parallel nodes, find the convergence node
                next_nodes = []
                for t in targets:
                    next_nodes.extend(self.graph._edges.get(t, []))
                unique_next = list(dict.fromkeys(next_nodes))   # preserve order, dedup

                if len(unique_next) == 1:
                    node = unique_next[0]
                elif not unique_next:
                    node = None
                else:
                    # Ambiguous convergence -- run all but last sequentially
                    for n in unique_next[:-1]:
                        fn2 = self.graph._nodes.get(n)
                        if fn2:
                            state = fn2(state)
                    node = unique_next[-1]
            elif len(targets) == 1:
                # ── Sequential advance ─────────────────────────────────────
                node = targets[0]
            else:
                node = None

        # Run finish node if it was set and not yet executed
        if node == self.graph._finish:
            fn = self.graph._nodes.get(node)
            if fn:
                sse_log(Channel.WRK, f"Executing node -> [{node}]")
                state = fn(state)

        return state


# ══════════════════════════════════════════════════════════════════════════════
# Build & compile the Glass-Box graph
# ══════════════════════════════════════════════════════════════════════════════

def build_workflow() -> CompiledGraph:
    """
    Constructs and compiles the Glass-Box multi-agent workflow graph.
    """
    g = StateGraph(GraphState)

    # Register nodes
    g.add_node("context_extractor",   run_context_extractor)
    g.add_node("quant_gatherer",      run_quant_gatherer)
    g.add_node("sentiment_analyst",   run_sentiment_analyst)
    g.add_node("master_synthesizer",  run_master_synthesizer)

    # Wire edges
    g.set_entry_point("context_extractor")
    g.add_parallel_edges("context_extractor", ["quant_gatherer", "sentiment_analyst"])
    g.add_edge("quant_gatherer",    "master_synthesizer")
    g.add_edge("sentiment_analyst", "master_synthesizer")
    g.set_finish_point("master_synthesizer")

    return g.compile()


# ══════════════════════════════════════════════════════════════════════════════
# Public runner
# ══════════════════════════════════════════════════════════════════════════════

def run_analysis(company_query: str) -> GraphState:
    """
    Entry-point for the Glass-Box analysis workflow.

    Args:
        company_query: Fuzzy company name (e.g. "Tata", "Reliance", "SBI")

    Returns:
        Final GraphState with synthesis_report populated.
    """
    from backend.core.sse_logger import _event_log
    _event_log.clear()   # reset log for fresh run

    sse_separator(f"GLASS-BOX  ANALYSIS  START  --  query='{company_query}'")
    sse_log(Channel.WRK, f"Initialising workflow for query: '{company_query}'")
    sse_log(Channel.WRK, "Graph topology: CTX -> [QNT || SNT] -> SYN")

    workflow   = build_workflow()
    start_time = time.perf_counter()

    initial: GraphState = {"raw_query": company_query}
    final_state = workflow.invoke(initial)

    elapsed = round((time.perf_counter() - start_time) * 1000, 1)
    sse_separator(f"WORKFLOW COMPLETE  --  {elapsed} ms")

    _print_final_report(final_state, elapsed)
    return final_state


def _print_final_report(state: GraphState, elapsed_ms: float) -> None:
    """Pretty-print the synthesis report to console."""
    from backend.core.sse_logger import ANSI
    report = state.get("synthesis_report", {})
    if not report:
        print(f"\n{ANSI.RED}[ERR] No synthesis report generated.{ANSI.RESET}")
        return

    print(f"""
{ANSI.BOLD}+==============================================================+
|           G L A S S - B O X   F I N A L   R E P O R T       |
+==============================================================+{ANSI.RESET}

  {ANSI.BOLD}Company     :{ANSI.RESET}  {report.get('company')} ({report.get('ticker')})
  {ANSI.BOLD}Sector      :{ANSI.RESET}  {report.get('sector')}
  {ANSI.BOLD}Sentiment   :{ANSI.RESET}  {report.get('sentiment_label')}  ({report.get('composite_sentiment'):+.4f})
  {ANSI.BOLD}Anomalies   :{ANSI.RESET}  {[f['flag'] for f in report.get('anomaly_flags', [])] or 'None'}

  {ANSI.BOLD}Sub-Scores  :{ANSI.RESET}
    Signal Agreement : {report['sub_scores']['signal_agreement']:.4f}
    Data Freshness   : {report['sub_scores']['data_freshness']:.4f}
    Anomaly Severity : {report['sub_scores']['anomaly_severity']:.4f}

  {ANSI.GREEN}{ANSI.BOLD}CONFIDENCE SCORE  :  {report.get('confidence_score')}/100{ANSI.RESET}
  {ANSI.GREEN}{ANSI.BOLD}RECOMMENDATION    :  {report.get('recommendation')}{ANSI.RESET}

  {ANSI.DIM}Generated : {report.get('generated_at')}   |   Elapsed: {elapsed_ms} ms{ANSI.RESET}
""")
