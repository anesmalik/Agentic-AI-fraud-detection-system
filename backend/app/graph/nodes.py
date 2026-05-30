"""
LangGraph node functions for the fraud detection pipeline.

Each node receives the full graph state and returns a dict of fields to update.
Nodes are pure functions -- they don't modify state directly, they return changes.

Node responsibilities:
    intake_node    -- validate transaction, generate job_id
    evidence_node  -- run all tools, collect raw evidence
    primary_node   -- run primary agent analysis
    review_node    -- run reviewer agent (blind -- no primary verdict)
    synthesis_node -- compare verdicts, produce final decision
    error_node     -- handle failures gracefully
"""

import uuid
import time
from backend.app.graph.state import FraudAnalysisState
from backend.app.schemas.transaction import Transaction
from backend.app.schemas.decision import FraudDecision, Verdict, RecommendedAction
from backend.app.tools.ml_detector import ml_fraud_detector
from backend.app.tools.behavioral import behavioral_analyzer
from backend.app.tools.history import transaction_history
from backend.app.tools.risk_calculator import risk_calculator
from backend.app.agents.primary import analyze_transaction
from backend.app.agents.reviewer import review_transaction
from backend.app.agents.synthesis import synthesize
from backend.app.store.customers import CustomerStore

_customer_store = None

def get_customer_store() -> CustomerStore:
    """Lazy-loaded customer store singleton."""
    global _customer_store
    if _customer_store is None:
        _customer_store = CustomerStore()
    return _customer_store


def emit_event(state: FraudAnalysisState, event_type: str, data: dict) -> list[dict]:
    """
    Append a streaming event to the state's event log.

    Events are replayed to reconnecting SSE clients in Module 9.
    Each event has a type, data payload, and timestamp.

    Args:
        state: Current graph state.
        event_type: Event category (step_start, tool_result, step_complete, etc.)
        data: Event payload dict.

    Returns:
        Updated stream_events list with the new event appended.
    """
    events = list(state.get("stream_events", []))
    events.append({
        "type": event_type,
        "data": data,
        "timestamp": time.time()
    })
    return events


def intake_node(state: FraudAnalysisState) -> dict:
    """
    Validate the incoming transaction and initialize the job.

    First node in the graph. Generates a job_id if not already set
    and verifies the transaction is a valid Transaction instance.

    Returns error state if transaction is missing or invalid.
    """
    try:
        transaction = state.get("transaction")
        if not transaction:
            return {
                "error": "No transaction provided",
                "stream_events": emit_event(state, "error", {"message": "No transaction provided"})
            }

        job_id = state.get("job_id") or str(uuid.uuid4())
        events = emit_event(state, "step_start", {
            "step": "intake",
            "message": f"Starting analysis for transaction {transaction.transaction_id}"
        })

        return {
            "job_id": job_id,
            "stream_events": events,
            "error": None
        }
    except Exception as e:
        return {"error": str(e)}


def evidence_node(state: FraudAnalysisState) -> dict:
    """
    Run all four tools and collect raw evidence for both agents.

    Both agents receive the same evidence. The primary agent receives
    all of it. The reviewer receives everything EXCEPT the primary's
    verdict -- that separation happens in review_node.

    Stores customer profile lookup for ML tool invocation.
    """
    try:
        transaction = state["transaction"]
        customer_store = get_customer_store()
        profile = customer_store.get(transaction.customer_id)

        events = emit_event(state, "step_start", {
            "step": "evidence_gathering",
            "message": "Running ML model and behavioral analysis..."
        })

        if not profile:
            return {
                "error": f"Customer {transaction.customer_id} not found",
                "stream_events": events
            }

        # Build customer profile dict for ML tool
        customer_profile_dict = {
            "customer_id": profile.customer_id,
            "avg_transaction_amount": profile.avg_transaction_amount,
            "transaction_frequency": profile.transaction_frequency,
            "primary_categories": profile.primary_categories,
            "country": profile.country,
            "account_age_days": profile.account_age_days
        }

        # Run ML detector
        ml_evidence = ml_fraud_detector.invoke({
            "transaction": transaction.model_dump(mode="json"),
            "customer_profile": customer_profile_dict
        })
        events = emit_event(
            {**state, "stream_events": events},
            "tool_result",
            {"tool": "ml_fraud_detector", "fraud_probability": ml_evidence["fraud_probability"]}
        )

        # Run behavioral analyzer
        behavioral_evidence = behavioral_analyzer.invoke({
            "customer_id": transaction.customer_id,
            "transaction": transaction.model_dump(mode="json")
        })
        events = emit_event(
            {**state, "stream_events": events},
            "tool_result",
            {"tool": "behavioral_analyzer", "anomaly_count": behavioral_evidence["anomaly_count"]}
        )

        # Run transaction history
        history_evidence = transaction_history.invoke({
            "customer_id": transaction.customer_id,
            "limit": 10
        })
        events = emit_event(
            {**state, "stream_events": events},
            "tool_result",
            {"tool": "transaction_history", "count": history_evidence["count"]}
        )

        events = emit_event(
            {**state, "stream_events": events},
            "step_complete",
            {"step": "evidence_gathering", "message": "Evidence collection complete"}
        )

        return {
            "ml_evidence": ml_evidence,
            "behavioral_evidence": behavioral_evidence,
            "history_evidence": history_evidence,
            "stream_events": events
        }
    except Exception as e:
        return {"error": str(e)}


def primary_node(state: FraudAnalysisState) -> dict:
    """
    Run the primary analyst agent.

    Passes the transaction to the primary agent which autonomously
    calls tools and produces a FraudDecision. The agent re-runs
    tools internally -- the evidence_node results are used for
    routing decisions and reviewer context, not passed directly
    to the agent (the agent calls tools itself).
    """
    try:
        transaction = state["transaction"]
        events = emit_event(state, "step_start", {
            "step": "primary_analysis",
            "message": "Primary analyst agent investigating..."
        })

        primary_decision = analyze_transaction(transaction)

        events = emit_event(
            {**state, "stream_events": events},
            "step_complete",
            {
                "step": "primary_analysis",
                "verdict": primary_decision.verdict.value,
                "confidence": primary_decision.agent_confidence
            }
        )

        return {
            "primary_decision": primary_decision,
            "stream_events": events
        }
    except Exception as e:
        return {"error": str(e)}


def review_node(state: FraudAnalysisState) -> dict:
    """
    Run the blind reviewer agent.

    Passes ML evidence to the reviewer but NOT the primary decision.
    This is the blind review protocol -- the reviewer forms its own
    independent verdict without anchoring to the primary's conclusion.
    """
    try:
        transaction = state["transaction"]
        ml_evidence = state["ml_evidence"]

        events = emit_event(state, "step_start", {
            "step": "blind_review",
            "message": "Independent reviewer conducting blind analysis..."
        })

        # Critical: pass ml_evidence but NOT primary_decision
        review_verdict = review_transaction(transaction, ml_evidence)

        events = emit_event(
            {**state, "stream_events": events},
            "step_complete",
            {
                "step": "blind_review",
                "verdict": review_verdict.verdict,
                "confidence": review_verdict.confidence
            }
        )

        return {
            "review_verdict": review_verdict,
            "stream_events": events
        }
    except Exception as e:
        return {"error": str(e)}


def synthesis_node(state: FraudAnalysisState) -> dict:
    """
    Compare primary and reviewer verdicts and produce the final decision.

    If the reviewer was skipped (high-confidence legitimate), uses the
    primary decision directly. Otherwise runs synthesis to resolve
    any disagreement between the two agents.
    """
    try:
        primary_decision = state["primary_decision"]
        review_verdict = state.get("review_verdict")

        events = emit_event(state, "step_start", {
            "step": "synthesis",
            "message": "Synthesizing agent verdicts..."
        })

        if review_verdict is None:
            # Reviewer was skipped -- primary decision is final
            final_decision = primary_decision
        else:
            final_decision = synthesize(primary_decision, review_verdict)

        events = emit_event(
            {**state, "stream_events": events},
            "final_result",
            {
                "step": "synthesis",
                "verdict": final_decision.verdict.value,
                "recommended_action": final_decision.recommended_action.value,
                "reviewer_agreement": final_decision.reviewer_agreement
            }
        )

        return {
            "final_decision": final_decision,
            "stream_events": events
        }
    except Exception as e:
        return {"error": str(e)}


def error_node(state: FraudAnalysisState) -> dict:
    """
    Handle pipeline failures gracefully.

    Produces a safe fallback FraudDecision that flags for human review
    rather than blocking or approving. Always safer to escalate than
    to make an automated decision on incomplete analysis.
    """
    error_msg = state.get("error", "Unknown error")
    transaction = state.get("transaction")
    transaction_id = transaction.transaction_id if transaction else "UNKNOWN"

    events = emit_event(state, "error", {
        "message": error_msg,
        "transaction_id": transaction_id
    })

    fallback_decision = FraudDecision(
        transaction_id=transaction_id,
        verdict=Verdict.suspicious,
        ml_confidence=0.0,
        agent_confidence=0.0,
        risk_factors=[],
        explanation=f"Analysis failed due to error: {error_msg}. Flagged for manual review.",
        recommended_action=RecommendedAction.flag_for_review,
        reviewer_agreement=False,
        escalation_reason=f"Pipeline error: {error_msg}",
        analysis_duration_ms=0
    )

    return {
        "final_decision": fallback_decision,
        "stream_events": events
    }