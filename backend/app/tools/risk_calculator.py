"""
Risk score aggregator for fraud detection.

Combines signals from the ML model and behavioral analyzer into a single
risk score and risk level. Used by agents as a summary signal after
running the other tools.

Weighting rationale:
    ML model (50%)      -- most reliable signal, trained on labeled fraud data
    Behavioral (30%)    -- strong signal, customer-specific context
    Rule violations (20%) -- catches edge cases the other two might miss

A circuit breaker pattern overrides the weighted score for extreme cases:
if any single signal is definitive (ML > 0.95 or 4+ anomalies), the risk
level is set to critical regardless of the weighted score.
"""

from langchain_core.tools import tool


def calculate_risk(ml_probability: float, anomaly_count: int, rule_violations: int = 0) -> dict:
    """
    Compute an aggregate risk score from multiple fraud signals.

    Args:
        ml_probability: Fraud probability from ml_fraud_detector (0-1).
        anomaly_count: Number of behavioral anomalies from behavioral_analyzer.
        rule_violations: Number of hard rule violations (e.g. blacklisted merchant).
            Defaults to 0 since we don't have a rule engine yet.

    Returns:
        Dict with risk_score (0-100), risk_level, and score breakdown.
    """
    # Normalize each signal to 0-100
    ml_score = ml_probability * 100
    behavioral_score = min(100, anomaly_count * 25)  # each anomaly = 25 points, cap at 100
    rule_score = min(100, rule_violations * 50)      # each violation = 50 points, cap at 100

    # Weighted combination
    weighted_score = (
        ml_score * 0.50 +
        behavioral_score * 0.30 +
        rule_score * 0.20
    )
    risk_score = round(weighted_score, 1)

    # Map score to risk level
    if risk_score >= 75:
        risk_level = "critical"
    elif risk_score >= 50:
        risk_level = "high"
    elif risk_score >= 25:
        risk_level = "medium"
    else:
        risk_level = "low"

    # Circuit breaker -- override for definitive single signals
    if ml_probability > 0.95 or anomaly_count >= 4:
        risk_level = "critical"

    return {
        "risk_score": risk_score,
        "risk_level": risk_level,
        "breakdown": {
            "ml_contribution": round(ml_score * 0.50, 1),
            "behavioral_contribution": round(behavioral_score * 0.30, 1),
            "rule_contribution": round(rule_score * 0.20, 1)
        }
    }


@tool
def risk_calculator(ml_probability: float, anomaly_count: int, rule_violations: int = 0) -> dict:
    """
    Compute an aggregate risk score combining ML and behavioral signals.

    Use this AFTER running ml_fraud_detector and behavioral_analyzer to
    get a single summarized risk assessment before forming your verdict.

    Scoring weights:
        ML model probability : 50%
        Behavioral anomalies : 30% (each anomaly = 25 points)
        Rule violations      : 20% (each violation = 50 points)

    Circuit breaker: risk_level is forced to "critical" if ML probability
    exceeds 0.95 OR if 4+ behavioral anomalies are detected, regardless
    of the weighted score.

    Args:
        ml_probability: Fraud probability from ml_fraud_detector (0-1).
        anomaly_count: Number of anomalies from behavioral_analyzer.
        rule_violations: Hard rule violations, default 0.

    Returns:
        Dict with:
            - risk_score (float 0-100): aggregate risk
            - risk_level (str): low / medium / high / critical
            - breakdown (dict): contribution from each signal source
    """
    return calculate_risk(ml_probability, anomaly_count, rule_violations)