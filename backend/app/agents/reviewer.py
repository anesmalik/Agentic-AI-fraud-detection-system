"""
Independent reviewer agent for blind fraud review.

The reviewer agent analyzes the same transaction evidence as the primary
agent but forms its own verdict without seeing the primary's conclusion.
This prevents anchoring bias -- the tendency to agree with an existing
conclusion rather than reasoning independently.

Blind review protocol:
    - Reviewer receives transaction data and tool outputs (evidence)
    - Reviewer does NOT receive the primary agent's verdict
    - Both verdicts are compared in the synthesis step
    - Disagreements trigger escalation to human review

Why this matters:
    A single agent making fraud decisions has no safety net. Two independent
    agents catching different signals reduces both false positives (blocking
    legitimate transactions) and false negatives (missing real fraud).
"""

import os
import time
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from pydantic import BaseModel
from typing import Literal

from backend.app.schemas.transaction import Transaction
from backend.app.tools.behavioral import behavioral_analyzer
from backend.app.tools.history import transaction_history
from backend.app.tools.risk_calculator import risk_calculator

load_dotenv()

# Reviewer has access to behavioral and history tools but NOT ml_fraud_detector
# The ML result is passed in as pre-computed evidence to avoid running it twice
REVIEWER_TOOLS = [behavioral_analyzer, transaction_history, risk_calculator]

REVIEWER_SYSTEM_PROMPT = """You are an independent fraud review analyst conducting your own investigation. You are NOT reviewing another analyst's work -- you are forming your own independent conclusion based on the evidence provided.

## Your Approach
You have been given pre-computed ML model results as evidence. Use these alongside your own tool investigation:
1. Review the ML evidence provided to you
2. Run behavioral_analyzer to verify behavioral patterns yourself
3. Run transaction_history to examine the customer's recent activity
4. Run risk_calculator to aggregate all signals
5. Form your OWN independent verdict based on what YOU find

## Critical Instructions
- You are conducting an INDEPENDENT analysis, not validating someone else's work
- Do not be contrarian -- if the evidence clearly points one way, follow it
- Do not be a rubber stamp -- think critically about alternative explanations
- Consider: could there be a legitimate reason for each anomaly you find?
- When signals conflict, err toward caution (flag_for_review over block)

## Tools Available
- behavioral_analyzer: Run this yourself to verify behavioral patterns
- transaction_history: Examine recent activity for context
- risk_calculator: Aggregate your findings into a risk score

## Output JSON Format
Return your verdict as a JSON object with exactly this structure:
```json
{
  "verdict": "legitimate | suspicious | fraudulent",
  "confidence": 0.0,
  "key_evidence": ["string", "string"],
  "concerns": ["string", "string"],
  "recommended_action": "approve | flag_for_review | block"
}
```
Return ONLY the JSON object. No preamble, no explanation outside the JSON.
"""


class ReviewVerdict(BaseModel):
    """
    The reviewer agent's independent assessment of a transaction.

    Deliberately simpler than FraudDecision -- the reviewer produces
    a raw verdict that gets compared with the primary's conclusion
    in the synthesis step. The synthesis step produces the final
    FraudDecision that goes to the API.

    Fields:
        verdict: The reviewer's own fraud classification.
        confidence: How confident the reviewer is in its verdict (0-1).
        key_evidence: The main signals that drove this conclusion.
        concerns: Uncertainties or alternative explanations considered.
        recommended_action: What the reviewer thinks should happen.
    """
    verdict: Literal["legitimate", "suspicious", "fraudulent"]
    confidence: float
    key_evidence: list[str]
    concerns: list[str]
    recommended_action: Literal["approve", "flag_for_review", "block"]


def run_reviewer_loop(llm_with_tools, messages: list) -> list:
    """
    Execute the reviewer agent's tool-calling loop.

    Same pattern as the primary agent loop but scoped to reviewer tools.

    Args:
        llm_with_tools: LLM with reviewer tools bound.
        messages: Initial messages including system prompt and evidence.

    Returns:
        Final message list after all tool calls complete.
    """
    tool_map = {t.name: t for t in REVIEWER_TOOLS}

    while True:
        response = llm_with_tools.invoke(messages)
        messages.append(response)

        if not response.tool_calls:
            break

        for tool_call in response.tool_calls:
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]

            if tool_name not in tool_map:
                result = {"error": f"Unknown tool: {tool_name}"}
            else:
                try:
                    result = tool_map[tool_name].invoke(tool_args)
                except Exception as e:
                    result = {"error": str(e)}

            messages.append(ToolMessage(
                content=str(result),
                tool_call_id=tool_call["id"]
            ))

    return messages


def parse_review_verdict(response_text: str) -> ReviewVerdict:
    """
    Parse the reviewer's JSON output into a ReviewVerdict.

    Falls back to a cautious suspicious verdict if parsing fails,
    which will trigger escalation in synthesis -- the safe default.

    Args:
        response_text: The reviewer agent's final message text.

    Returns:
        ReviewVerdict instance. Never raises.
    """
    import json
    import re

    json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
    if json_match:
        try:
            data = json.loads(json_match.group())
            return ReviewVerdict(
                verdict=data.get("verdict", "suspicious"),
                confidence=float(data.get("confidence", 0.5)),
                key_evidence=data.get("key_evidence", []),
                concerns=data.get("concerns", []),
                recommended_action=data.get("recommended_action", "flag_for_review")
            )
        except Exception as e:
            print(f"Failed to parse reviewer output: {e}")

    print("Warning: Could not parse reviewer output, using cautious fallback")
    return ReviewVerdict(
        verdict="suspicious",
        confidence=0.0,
        key_evidence=[],
        concerns=["Reviewer output parsing failed"],
        recommended_action="flag_for_review"
    )


def review_transaction(transaction: Transaction, ml_evidence: dict) -> ReviewVerdict:
    """
    Run the blind reviewer analysis on a transaction.

    The reviewer receives the ML evidence as pre-computed facts but
    conducts its own behavioral and history investigation independently.
    It never sees the primary agent's verdict.

    Args:
        transaction: The transaction being investigated.
        ml_evidence: Output from ml_fraud_detector, passed as evidence
            so we don't run the ML model twice. Contains fraud_probability
            and top_risk_factors.

    Returns:
        ReviewVerdict with the reviewer's independent assessment.
    """
    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0,
        api_key=os.getenv("OPENAI_API_KEY")
    )
    llm_with_tools = llm.bind_tools(REVIEWER_TOOLS)

    user_message = f"""Please conduct an independent fraud analysis for this transaction.

Transaction Details:
    Transaction ID : {transaction.transaction_id}
    Customer ID    : {transaction.customer_id}
    Amount         : ${transaction.amount:.2f}
    Type           : {transaction.transaction_type.value}
    Category       : {transaction.merchant_category}
    Timestamp      : {transaction.timestamp}
    Weekend        : {transaction.is_weekend}
    Country        : {transaction.customer_country}

Pre-computed ML Evidence (use as one input among many):
    Fraud Probability : {ml_evidence.get('fraud_probability', 'N/A')}
    Above Threshold   : {ml_evidence.get('is_above_threshold', 'N/A')}
    Top ML Factors    : {ml_evidence.get('top_risk_factors', [])}

Now conduct your own investigation using the available tools and form your independent verdict.
"""

    messages = [
        SystemMessage(content=REVIEWER_SYSTEM_PROMPT),
        HumanMessage(content=user_message)
    ]

    messages = run_reviewer_loop(llm_with_tools, messages)
    final_response = messages[-1].content
    return parse_review_verdict(final_response)