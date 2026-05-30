"""
Transaction history retrieval tool for fraud detection agents.

Provides agents with raw transaction history so they can reason about
context that structured anomaly detection might miss. For example:
"This customer made 3 large electronics purchases last month -- maybe
they're furnishing a new home, not committing fraud."

This is a retrieval tool, not an analysis tool. The agent does the reasoning.
"""

from langchain_core.tools import tool
from backend.app.tools.behavioral import get_stores


@tool
def transaction_history(customer_id: str, limit: int = 10) -> dict:
    """
    Fetch recent transaction history for a customer.

    Use this to understand the customer's recent activity before making
    a fraud determination. Look for patterns like:
        - Recent large purchases in the same category (legitimate shopping spree)
        - Sudden change in transaction frequency
        - Previous transactions from the same country as the current one
        - Recurring transactions that explain unusual amounts

    Args:
        customer_id: The customer to look up.
        limit: Number of recent transactions to return (default 10, max 20).

    Returns:
        Dict with:
            - transactions (list): recent transactions sorted newest first,
              each with amount, merchant_category, timestamp, customer_country,
              is_fraud label (from training data)
            - count (int): number of transactions returned
            - customer_found (bool): False if customer ID doesn't exist
    """
    _, transaction_store = get_stores()

    limit = min(limit, 20)  # cap at 20 to avoid overwhelming the agent context
    recent = transaction_store.get_recent(customer_id, limit=limit)

    if not recent:
        return {
            "customer_found": False,
            "transactions": [],
            "count": 0
        }

    # Return only fields useful for agent reasoning -- drop internal labels
    clean_txns = []
    for t in recent:
        clean_txns.append({
            "transaction_id": t["transaction_id"],
            "amount": t["amount"],
            "merchant_category": t["merchant_category"],
            "transaction_type": t["transaction_type"],
            "timestamp": str(t["timestamp"]),
            "customer_country": t["customer_country"],
            "is_weekend": t["is_weekend"]
        })

    return {
        "customer_found": True,
        "transactions": clean_txns,
        "count": len(clean_txns)
    }