"""
LangGraph state definition for the fraud detection pipeline.

The state is a TypedDict that flows through every node in the graph.
Each node reads from state and returns a dict of fields to update.
Fields start as None and are populated as the pipeline progresses.

Why TypedDict over a Pydantic model:
    LangGraph requires TypedDict for state definitions. Pydantic models
    are used at the boundaries (input Transaction, output FraudDecision)
    but the internal state uses TypedDict for LangGraph compatibility.
"""

from typing import TypedDict, Optional
from backend.app.schemas.transaction import Transaction
from backend.app.schemas.decision import FraudDecision
from backend.app.agents.reviewer import ReviewVerdict


class FraudAnalysisState(TypedDict):
    """
    Shared state flowing through the fraud detection graph.

    Fields are populated progressively as nodes execute:
        intake_node    → transaction, job_id
        evidence_node  → ml_evidence, behavioral_evidence, history_evidence
        primary_node   → primary_decision
        review_node    → review_verdict
        synthesis_node → final_decision
        error_node     → error

    stream_events accumulates SSE events emitted by each node.
    Used in Module 9 to replay events to reconnecting clients.
    """
    transaction: Optional[Transaction]
    job_id: str
    ml_evidence: Optional[dict]
    behavioral_evidence: Optional[dict]
    history_evidence: Optional[dict]
    primary_decision: Optional[FraudDecision]
    review_verdict: Optional[ReviewVerdict]
    final_decision: Optional[FraudDecision]
    stream_events: list[dict]
    error: Optional[str]
    retry_count: int