"""
Synthesis step -- combines primary and reviewer verdicts into a final FraudDecision.

The synthesis step is deterministic (no LLM involved). It applies fixed rules
to compare the two independent verdicts and resolve any disagreements.

Disagreement resolution rules:
    Both agree          → use shared verdict, average confidences
    Mild disagreement   → use more cautious verdict, flag for review
    Strong disagreement → always flag for human review with both explanations

Why no LLM in synthesis:
    Adding a third LLM call here would add latency and cost without much benefit.
    The disagreement rules are simple enough to express as code, and keeping
    synthesis deterministic makes the system more predictable and auditable.
"""

from backend.app.schemas.decision import (
    FraudDecision, Verdict, RecommendedAction, RiskFactor, Severity, RiskFactorSource
)
from backend.app.agents.reviewer import ReviewVerdict


# Verdict severity order for determining which is more cautious
VERDICT_SEVERITY = {
    "legitimate": 0,
    "suspicious": 1,
    "fraudulent": 2
}


def synthesize(
    primary_decision: FraudDecision,
    review_verdict: ReviewVerdict
) -> FraudDecision:
    """
    Compare primary and reviewer verdicts and produce the final FraudDecision.

    Synthesis rules:
        1. Both agree on verdict:
               Use shared verdict, average confidences, combine risk factors.
        2. Mild disagreement (one step apart, e.g. legitimate vs suspicious):
               Use the more cautious verdict.
               Set recommended_action to flag_for_review.
               Note both perspectives in escalation_reason.
        3. Strong disagreement (two steps apart, e.g. legitimate vs fraudulent):
               Always flag for human review regardless of confidences.
               Include both agents' full reasoning in escalation_reason.

    Args:
        primary_decision: FraudDecision from the primary agent.
        review_verdict: ReviewVerdict from the reviewer agent.

    Returns:
        Final FraudDecision with reviewer_agreement and escalation details set.
    """
    primary_severity = VERDICT_SEVERITY[primary_decision.verdict.value]
    reviewer_severity = VERDICT_SEVERITY[review_verdict.verdict]
    disagreement_gap = abs(primary_severity - reviewer_severity)

    reviewer_agreement = disagreement_gap == 0
    avg_confidence = round(
        (primary_decision.agent_confidence + review_verdict.confidence) / 2, 3
    )

    # Add reviewer concerns as additional risk factors
    combined_risk_factors = list(primary_decision.risk_factors)
    for concern in review_verdict.key_evidence:
        combined_risk_factors.append(RiskFactor(
            factor_name="reviewer_evidence",
            severity=Severity.medium,
            description=concern,
            contribution_score=0.3,
            source=RiskFactorSource.agent_reasoning
        ))

    if disagreement_gap == 0:
        # Full agreement -- use primary verdict as-is
        return FraudDecision(
            transaction_id=primary_decision.transaction_id,
            verdict=primary_decision.verdict,
            ml_confidence=primary_decision.ml_confidence,
            agent_confidence=avg_confidence,
            risk_factors=combined_risk_factors,
            explanation=primary_decision.explanation,
            recommended_action=primary_decision.recommended_action,
            reviewer_agreement=True,
            reviewer_independent_verdict=Verdict(review_verdict.verdict),
            escalation_reason=primary_decision.escalation_reason,
            analysis_duration_ms=primary_decision.analysis_duration_ms
        )

    elif disagreement_gap == 1:
        # Mild disagreement -- use more cautious verdict
        if primary_severity > reviewer_severity:
            cautious_verdict = primary_decision.verdict
        else:
            cautious_verdict = Verdict(review_verdict.verdict)

        escalation_reason = (
            f"Mild disagreement between agents: primary said '{primary_decision.verdict.value}' "
            f"(confidence {primary_decision.agent_confidence:.0%}), "
            f"reviewer said '{review_verdict.verdict}' "
            f"(confidence {review_verdict.confidence:.0%}). "
            f"Reviewer concerns: {'; '.join(review_verdict.concerns)}"
        )

        return FraudDecision(
            transaction_id=primary_decision.transaction_id,
            verdict=cautious_verdict,
            ml_confidence=primary_decision.ml_confidence,
            agent_confidence=avg_confidence,
            risk_factors=combined_risk_factors,
            explanation=primary_decision.explanation,
            recommended_action=RecommendedAction.flag_for_review,
            reviewer_agreement=False,
            reviewer_independent_verdict=Verdict(review_verdict.verdict),
            escalation_reason=escalation_reason,
            analysis_duration_ms=primary_decision.analysis_duration_ms
        )

    else:
        # Strong disagreement -- always escalate to human
        escalation_reason = (
            f"STRONG DISAGREEMENT: Primary agent verdict '{primary_decision.verdict.value}' "
            f"conflicts with reviewer verdict '{review_verdict.verdict}'. "
            f"Primary explanation: {primary_decision.explanation} "
            f"Reviewer key evidence: {'; '.join(review_verdict.key_evidence)}. "
            f"Reviewer concerns: {'; '.join(review_verdict.concerns)}. "
            f"Human review required."
        )

        return FraudDecision(
            transaction_id=primary_decision.transaction_id,
            verdict=Verdict.suspicious,
            ml_confidence=primary_decision.ml_confidence,
            agent_confidence=avg_confidence,
            risk_factors=combined_risk_factors,
            explanation=f"Agents strongly disagreed. {primary_decision.explanation}",
            recommended_action=RecommendedAction.flag_for_review,
            reviewer_agreement=False,
            reviewer_independent_verdict=Verdict(review_verdict.verdict),
            escalation_reason=escalation_reason,
            analysis_duration_ms=primary_decision.analysis_duration_ms
        )