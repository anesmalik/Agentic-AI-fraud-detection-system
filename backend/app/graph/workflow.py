"""
LangGraph workflow definition for the fraud detection pipeline.

Compiles all nodes and edges into a runnable StateGraph. The workflow
handles conditional routing (skip reviewer for high-confidence legitimate
cases) and error propagation (any node failure routes to error_node).

Usage:
    from backend.app.graph.workflow import run_fraud_analysis
    decision = run_fraud_analysis(transaction)
"""

from langgraph.graph import StateGraph, END
from backend.app.graph.state import FraudAnalysisState
from backend.app.graph.nodes import (
    intake_node,
    evidence_node,
    primary_node,
    review_node,
    synthesis_node,
    error_node
)


def route_after_primary(state: FraudAnalysisState) -> str:
    """
    Decide whether to skip the reviewer after primary analysis.

    Skip reviewer only when:
        - ML confidence > 0.98 (very high certainty)
        - Primary verdict is legitimate (never skip for fraud verdicts)

    Rationale: The reviewer's main value is catching false positives --
    legitimate transactions wrongly flagged as fraud. If the ML model
    is 98%+ confident the transaction is legitimate, the reviewer adds
    little value and we save one LLM call.

    We never skip review for suspicious or fraudulent verdicts because
    the cost of a false negative (missed fraud) exceeds the cost of
    an extra LLM call.

    Returns:
        "synthesis" to skip reviewer, "review" to run reviewer.
    """
    if state.get("error"):
        return "error"

    primary_decision = state.get("primary_decision")
    ml_evidence = state.get("ml_evidence", {})

    if (
        primary_decision and
        primary_decision.verdict.value == "legitimate" and
        ml_evidence.get("fraud_probability", 1.0) < 0.02  # < 2% fraud probability
    ):
        return "synthesis"

    return "review"


def route_after_node(state: FraudAnalysisState) -> str:
    """
    Check for errors after any node and route to error_node if found.

    Returns:
        "error" if state has an error, otherwise the next node name.
    """
    if state.get("error"):
        return "error"
    return "continue"


def build_graph() -> StateGraph:
    """
    Construct and compile the fraud detection LangGraph workflow.

    Graph structure:
        intake → evidence → primary → (conditional) → review → synthesis
                                   └──────────────────────────↑
                                     (skip if high-confidence legitimate)

    Any node failure routes to error_node which produces a safe fallback.

    Returns:
        Compiled LangGraph workflow ready for invocation.
    """
    graph = StateGraph(FraudAnalysisState)

    # Register all nodes
    graph.add_node("intake", intake_node)
    graph.add_node("evidence", evidence_node)
    graph.add_node("primary", primary_node)
    graph.add_node("review", review_node)
    graph.add_node("synthesis", synthesis_node)
    graph.add_node("error", error_node)

    # Set entry point
    graph.set_entry_point("intake")

    # Linear edges with error checking
    graph.add_conditional_edges(
        "intake",
        lambda s: "error" if s.get("error") else "continue",
        {"continue": "evidence", "error": "error"}
    )
    graph.add_conditional_edges(
        "evidence",
        lambda s: "error" if s.get("error") else "continue",
        {"continue": "primary", "error": "error"}
    )

    # Conditional routing after primary -- skip or run reviewer
    graph.add_conditional_edges(
        "primary",
        route_after_primary,
        {
            "review": "review",
            "synthesis": "synthesis",
            "error": "error"
        }
    )

    graph.add_conditional_edges(
        "review",
        lambda s: "error" if s.get("error") else "continue",
        {"continue": "synthesis", "error": "error"}
    )

    # Synthesis and error both end the graph
    graph.add_edge("synthesis", END)
    graph.add_edge("error", END)

    return graph.compile()


# Module-level compiled graph -- built once, reused for every transaction
fraud_graph = build_graph()


def run_fraud_analysis(transaction, job_id: str = None):
    """
    Run the complete fraud detection pipeline for a single transaction.

    Entry point for the FastAPI backend and CLI testing.

    Args:
        transaction: Validated Transaction instance.
        job_id: Optional job ID for tracking. Generated if not provided.

    Returns:
        FraudDecision from the synthesis node (or error fallback).
    """
    import uuid
    initial_state = FraudAnalysisState(
        transaction=transaction,
        job_id=job_id or str(uuid.uuid4()),
        ml_evidence=None,
        behavioral_evidence=None,
        history_evidence=None,
        primary_decision=None,
        review_verdict=None,
        final_decision=None,
        stream_events=[],
        error=None,
        retry_count=0
    )

    final_state = fraud_graph.invoke(initial_state)
    return final_state["final_decision"]