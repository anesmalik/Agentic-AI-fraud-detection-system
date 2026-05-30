"""
Behavioral analysis tool for fraud detection.

Compares an incoming transaction against the customer's established
spending patterns to flag anomalies. Works alongside the ML model --
the ML model detects pattern similarity to known fraud, while behavioral
analysis detects deviation from THIS customer's specific baseline.

A $500 transaction might be normal for one customer and highly anomalous
for another. The ML model alone can't make that distinction without
behavioral context.
"""

from langchain_core.tools import tool
from backend.app.store.customers import CustomerStore
from backend.app.store.transactions import TransactionStore

# Module-level store instances -- loaded once at startup
_customer_store = None
_transaction_store = None


def get_stores() -> tuple[CustomerStore, TransactionStore]:
    """
    Return cached store instances, initializing on first call.
    
    Lazy initialization avoids loading CSVs at import time,
    which would slow down every module that imports this file.
    """
    global _customer_store, _transaction_store
    if _customer_store is None:
        _customer_store = CustomerStore()
        _transaction_store = TransactionStore()
    return _customer_store, _transaction_store


def analyze_behavior(customer_id: str, transaction: dict) -> dict:
    """
    Compare a transaction against the customer's behavioral baseline.

    Checks four anomaly types:
        amount_anomaly    -- transaction is more than 3x the customer's average
        new_category      -- merchant category not in customer's top 3 historical
        velocity_burst    -- more than 3 transactions in the last hour
        geo_anomaly       -- transaction country differs from customer's home country

    Args:
        customer_id: Customer to look up in the store.
        transaction: Transaction dict with all standard fields plus
            txn_count_last_hour for velocity detection.

    Returns:
        Dict with anomalies list, anomaly_count, and customer baseline stats.
        Returns error dict if customer not found.
    """
    customer_store, transaction_store = get_stores()

    profile = customer_store.get(customer_id)
    if not profile:
        return {"error": f"Customer {customer_id} not found in store"}

    stats = transaction_store.get_stats(customer_id)
    if not stats:
        return {"error": f"No transaction history for {customer_id}"}

    anomalies = []
    amount = transaction["amount"]

    # Check 1: Amount anomaly -- more than 3x customer's average
    if amount > profile.avg_transaction_amount * 3:
        ratio = round(amount / profile.avg_transaction_amount, 1)
        anomalies.append({
            "type": "amount_anomaly",
            "severity": "high" if ratio > 10 else "medium",
            "description": f"Amount ${amount:.2f} is {ratio}x the customer's average ${profile.avg_transaction_amount:.2f}"
        })

    # Check 2: New category -- not in customer's top historical categories
    if transaction["merchant_category"] not in stats["common_categories"]:
        anomalies.append({
            "type": "new_category",
            "severity": "medium",
            "description": f"Category '{transaction['merchant_category']}' is outside customer's usual: {stats['common_categories']}"
        })

    # Check 3: Velocity burst -- more than 3 transactions in last hour
    txn_count_last_hour = transaction.get("txn_count_last_hour", 0)
    if txn_count_last_hour > 3:
        anomalies.append({
            "type": "velocity_burst",
            "severity": "high",
            "description": f"{txn_count_last_hour} transactions in the last hour (threshold: 3)"
        })

    # Check 4: Geographic anomaly -- different country than customer's home
    if transaction["customer_country"] != profile.country:
        anomalies.append({
            "type": "geo_anomaly",
            "severity": "medium",
            "description": f"Transaction in {transaction['customer_country']} but customer is based in {profile.country}"
        })

    return {
        "anomalies": anomalies,
        "anomaly_count": len(anomalies),
        "customer_baseline": {
            "avg_amount": profile.avg_transaction_amount,
            "max_historical_amount": stats["max_amount"],
            "common_categories": stats["common_categories"],
            "home_country": profile.country,
            "account_age_days": profile.account_age_days,
            "transaction_count": stats["transaction_count"]
        }
    }


@tool
def behavioral_analyzer(customer_id: str, transaction: dict) -> dict:
    """
    Analyze a transaction for behavioral anomalies relative to the customer's history.

    Use this AFTER ml_fraud_detector to add customer-specific context.
    The ML model scores pattern similarity to known fraud globally.
    This tool detects deviation from THIS customer's individual baseline.

    Checks performed:
        - Amount anomaly: is this amount unusual for this specific customer?
        - New category: does this customer normally shop at this type of merchant?
        - Velocity burst: is this customer transacting unusually fast?
        - Geographic anomaly: is this transaction from an unexpected country?

    Args:
        customer_id: The customer ID from the transaction.
        transaction: Dict with transaction fields including:
            - amount, merchant_category, customer_country
            - txn_count_last_hour (int): recent velocity count

    Returns:
        Dict with:
            - anomalies (list): each anomaly has type, severity, description
            - anomaly_count (int): total number of anomalies detected
            - customer_baseline (dict): the normal patterns this was compared against
    """
    return analyze_behavior(customer_id, transaction)