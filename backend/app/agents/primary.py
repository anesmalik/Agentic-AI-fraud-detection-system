"""
Primary fraud analyst agent.

The primary agent is the first LLM to analyze a transaction. It autonomously
decides which tools to call, in what order, and reasons about the combined
evidence to produce a structured FraudDecision.

Design decisions:
    - temperature=0: fraud decisions need consistency, not creativity
    - GPT-4o-mini: cost-effective for high transaction volumes
    - structured output: forces the LLM to return a valid FraudDecision
      rather than free-form text that needs parsing

The agent does NOT see the reviewer's verdict -- that's intentional.
See Module 7 for the blind review protocol and why it matters.
"""

import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool

from backend.app.schemas.transaction import Transaction
from backend.app.schemas.decision import FraudDecision, Verdict, RecommendedAction, RiskFactor, Severity, RiskFactorSource
from backend.app.tools.ml_detector import ml_fraud_detector
from backend.app.tools.behavioral import behavioral_analyzer
from backend.app.tools.history import transaction_history
from backend.app.tools.risk_calculator import risk_calculator

load_dotenv()

# All tools available to the primary agent
TOOLS = [ml_fraud_detector, behavioral_analyzer, transaction_history, risk_calculator]

SYSTEM_PROMPT = """You are a senior financial fraud analyst with 10 years of experience investigating suspicious transactions. Your job is to analyze transactions thoroughly and produce accurate fraud determinations.

## Your Approach
Always follow this investigation sequence:
1. Run ml_fraud_detector first -- this gives you the objective ML score and SHAP explanations
2. Run behavioral_analyzer -- compare against this customer's specific patterns
3. Run transaction_history -- look at recent activity for context
4. Run risk_calculator -- aggregate all signals into a risk score
5. Reason about all evidence and form your verdict

## Tools Available
- ml_fraud_detector: ML model score (0-1) + SHAP feature explanations. Always start here.
- behavioral_analyzer: Detects anomalies vs customer's normal behavior. Run second.
- transaction_history: Recent transactions for context. Run third.
- risk_calculator: Aggregates all signals. Run last before forming verdict.

## Reasoning Guidelines
- Consider BOTH fraud and legitimate explanations for every signal
- A high ML score alone is not enough -- look for corroborating behavioral evidence
- Transaction history can explain anomalies (travel, shopping sprees, bill payment days)
- Account age matters: long-standing customers with clean history deserve more benefit of the doubt
- When uncertain, flag for review rather than blocking

## Output Requirements
You must return a structured verdict with:
- verdict: legitimate / suspicious / fraudulent
- ml_confidence: the fraud probability from ml_fraud_detector
- agent_confidence: your own confidence in your verdict (0-1)
- risk_factors: list of evidence items that influenced your decision
- explanation: 2-3 sentence human-readable summary for the analyst UI
- recommended_action: approve / flag_for_review / block
- escalation_reason: required if recommended_action is flag_for_review

## Recommended Action Guidelines
- approve: verdict is legitimate AND agent_confidence > 0.8
- flag_for_review: uncertain cases, conflicting signals, or suspicious verdict
- block: fraudulent verdict AND agent_confidence > 0.8

## Output JSON Format
Return your verdict as a JSON object with exactly this structure:
```json
{
  "verdict": "legitimate | suspicious | fraudulent",
  "ml_confidence": 0.0,
  "agent_confidence": 0.0,
  "risk_factors": [
    {
      "factor_name": "string",
      "severity": "low | medium | high | critical",
      "description": "string",
      "contribution_score": 0.0,
      "source": "ml_model | behavioral | rule_based | agent_reasoning"
    }
  ],
  "explanation": "2-3 sentence summary",
  "recommended_action": "approve | flag_for_review | block",
  "escalation_reason": "string or null"
}
```
Return ONLY the JSON object. No preamble, no explanation outside the JSON.
"""




def run_agent_loop(llm_with_tools, messages: list) -> tuple[list, list]:
    """
    Execute the agent's tool-calling loop until it reaches a final answer.

    The loop:
        1. Send messages to LLM
        2. If LLM returns tool calls, execute them and append results
        3. Repeat until LLM returns a text response (no more tool calls)

    Args:
        llm_with_tools: LLM instance with tools bound via .bind_tools()
        messages: Initial message list (system prompt + user message)

    Returns:
        Tuple of (final_messages, tool_results_summary)
    """
    tool_map = {t.name: t for t in TOOLS}
    tool_results_summary = []

    while True:
        response = llm_with_tools.invoke(messages)
        messages.append(response)

        # No tool calls means the agent is done reasoning
        if not response.tool_calls:
            break

        # Execute each tool call and append results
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

            tool_results_summary.append({
                "tool": tool_name,
                "result": result
            })

            # Append tool result in the format LangChain expects
            from langchain_core.messages import ToolMessage
            messages.append(ToolMessage(
                content=str(result),
                tool_call_id=tool_call["id"]
            ))

    return messages, tool_results_summary


def parse_agent_output(response_text: str, transaction_id: str) -> FraudDecision:
    """
    Parse the agent's final text response into a FraudDecision.

    Attempts JSON extraction first, falls back to a default suspicious
    verdict if parsing fails. Failures are logged for monitoring.

    Args:
        response_text: The agent's final message text.
        transaction_id: Used to populate the FraudDecision.

    Returns:
        FraudDecision instance. Never raises -- always returns something.
    """
    import json
    import re

    # Try to extract JSON from the response
    json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
    if json_match:
        try:
            data = json.loads(json_match.group())
            return FraudDecision(
                transaction_id=transaction_id,
                verdict=Verdict(data.get("verdict", "suspicious")),
                ml_confidence=float(data.get("ml_confidence", 0.5)),
                agent_confidence=float(data.get("agent_confidence", 0.5)),
                risk_factors=[RiskFactor(**rf) for rf in data.get("risk_factors", [])],
                explanation=data.get("explanation", "Agent analysis complete."),
                recommended_action=RecommendedAction(data.get("recommended_action", "flag_for_review")),
                reviewer_agreement=False,
                escalation_reason=data.get("escalation_reason"),
                analysis_duration_ms=0
            )
        except Exception as e:
            print(f"Failed to parse agent output: {e}")

    # Fallback: safe default when parsing fails
    print(f"Warning: Could not parse agent output for {transaction_id}, using fallback")
    return FraudDecision(
        transaction_id=transaction_id,
        verdict=Verdict.suspicious,
        ml_confidence=0.5,
        agent_confidence=0.0,
        risk_factors=[],
        explanation="Analysis completed but output parsing failed. Flagged for manual review.",
        recommended_action=RecommendedAction.flag_for_review,
        reviewer_agreement=False,
        escalation_reason="Automated parsing failure -- requires human review",
        analysis_duration_ms=0
    )


def analyze_transaction(transaction: Transaction) -> FraudDecision:
    """
    Run the primary agent analysis on a single transaction.

    Initializes the LLM, binds tools, runs the agent loop, and parses
    the structured output into a FraudDecision.

    Args:
        transaction: Validated Transaction instance from the API layer.

    Returns:
        FraudDecision with verdict, confidence, risk factors, and explanation.
    """
    import time
    start_time = time.time()

    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0,
        api_key=os.getenv("OPENAI_API_KEY")
    )
    llm_with_tools = llm.bind_tools(TOOLS)

    # Format transaction as a clear prompt for the agent
    user_message = f"""Please analyze this transaction for fraud:

Transaction ID: {transaction.transaction_id}
Customer ID: {transaction.customer_id}
Amount: ${transaction.amount:.2f}
Type: {transaction.transaction_type.value}
Merchant Category: {transaction.merchant_category}
Timestamp: {transaction.timestamp}
Weekend: {transaction.is_weekend}
Country: {transaction.customer_country}

Investigate thoroughly using all available tools, then provide your structured verdict as JSON.
"""

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=user_message)
    ]

    # Run the tool-calling loop
    messages, tool_results = run_agent_loop(llm_with_tools, messages)

    # Parse the final response
    final_response = messages[-1].content
    decision = parse_agent_output(final_response, transaction.transaction_id)

    # Set actual duration
    duration_ms = int((time.time() - start_time) * 1000)
    decision.analysis_duration_ms = duration_ms

    return decision