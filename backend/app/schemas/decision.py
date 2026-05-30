"""
Output schemas for the fraud detection system.

FraudDecision is the final output of the entire analysis pipeline.
Every field is populated by the time the result reaches the API response.

Schema hierarchy:
    Severity         -- enum for risk factor severity levels
    RiskFactorSource -- enum tracking which system component flagged a factor
    RiskFactor       -- individual evidence item contributing to the decision
    Verdict          -- enum for the final fraud classification
    RecommendedAction -- enum for what action the system recommends
    FraudDecision    -- the complete analysis result containing all of the above
"""

from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field, model_validator


class Severity(Enum):
    """
    Severity level of an individual risk factor.
    
    Used to visually prioritize risk factors in the UI and
    weight their importance in the final risk score.
    """
    low = "low"
    medium = "medium"
    high = "high"
    critical = "critical"


class RiskFactorSource(Enum):
    """
    Which component of the system produced this risk factor.
    
    Tracks the origin of each piece of evidence so analysts
    can assess how much weight to give it:
        ml_model       -- SHAP value from LightGBM (objective, computed)
        behavioral     -- anomaly detected by behavioral analyzer tool
        rule_based     -- triggered by a hard-coded rule (e.g. blacklisted merchant)
        agent_reasoning -- flagged by the LLM agent during reasoning (subjective)
    """
    ml_model = "ml_model"
    behavioral = "behavioral"
    rule_based = "rule_based"
    agent_reasoning = "agent_reasoning"


class RiskFactor(BaseModel):
    """
    A single piece of evidence contributing to the fraud decision.

    The system produces multiple risk factors per transaction, each
    representing one signal. ML factors use SHAP contribution scores.
    Agent factors are assigned by the LLM based on its reasoning.

    Fields:
        factor_name: Machine-readable identifier (e.g. "amount_vs_avg_ratio").
        severity: How serious this factor is on its own.
        description: Human-readable explanation for the analyst UI.
        contribution_score: 0-1 float representing how much this factor
            pushed the decision toward fraud. ML factors use SHAP values.
            Agent factors are LLM-assigned estimates.
        source: Which system component flagged this factor.
    """
    factor_name: str
    severity: Severity
    description: str
    contribution_score: float = Field(..., ge=0, le=1)
    source: RiskFactorSource


class Verdict(Enum):
    """Final fraud classification for a transaction."""
    legitimate = "legitimate"
    suspicious = "suspicious"
    fraudulent = "fraudulent"


class RecommendedAction(Enum):
    """
    Action the system recommends based on the verdict and confidence.
    
        approve        -- transaction is likely legitimate, let it through
        flag_for_review -- uncertain case, requires human analyst review
        block          -- high confidence fraud, reject the transaction
    
    When flag_for_review is set, FraudDecision.escalation_reason is required
    so the human analyst knows why it was flagged.
    """
    approve = "approve"
    flag_for_review = "flag_for_review"
    block = "block"


class FraudDecision(BaseModel):
    """
    The complete output of the fraud detection pipeline for one transaction.

    Produced by the synthesis step after both agents have independently
    analyzed the transaction. Contains the final verdict, all supporting
    evidence, and metadata about the analysis process.

    Fields:
        transaction_id: Links back to the original Transaction.
        verdict: Final fraud classification after synthesis.
        ml_confidence: LightGBM fraud probability (0-1).
            Reflects pattern similarity to known fraud in training data.
        agent_confidence: LLM agent's self-reported confidence (0-1).
            Reflects reasoning quality, not pattern matching.
            Can disagree with ml_confidence -- both are preserved.
        risk_factors: All evidence items that influenced the decision.
            Combination of ML SHAP values, behavioral flags, and agent reasoning.
        explanation: Human-readable summary for the analyst UI.
        recommended_action: What the system thinks should happen next.
        reviewer_agreement: Whether the reviewer agent agreed with the primary.
            False triggers escalation review in the synthesis step.
        reviewer_independent_verdict: The reviewer's own verdict before synthesis.
            Preserved for audit trail even if overridden by synthesis.
        escalation_reason: Required when recommended_action is flag_for_review.
            Tells the human analyst specifically why this needs their attention.
        analysis_duration_ms: Total pipeline runtime for performance monitoring.
    """
    transaction_id: str
    verdict: Verdict
    ml_confidence: float = Field(..., ge=0, le=1)
    agent_confidence: float = Field(..., ge=0, le=1)
    risk_factors: list[RiskFactor]
    explanation: str
    recommended_action: RecommendedAction
    reviewer_agreement: bool
    reviewer_independent_verdict: Optional[Verdict] = None
    escalation_reason: Optional[str] = None
    analysis_duration_ms: int

    @model_validator(mode="after")
    def check_escalation_reason(self):
        """Enforce that escalation_reason is always provided when flagging for review."""
        if self.recommended_action == RecommendedAction.flag_for_review and not self.escalation_reason:
            raise ValueError("escalation_reason is required when recommended_action is flag_for_review")
        return self