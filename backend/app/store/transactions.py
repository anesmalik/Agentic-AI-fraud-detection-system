"""
Synthetic transaction generation for fraud detection model training.

Generates two types of transactions:
    - Legitimate: consistent with each customer's normal behavior,
      including realistic noise (occasional new categories, travel periods,
      shopping sprees) so the model doesn't learn to treat any deviation as fraud.
    - Fraudulent: three difficulty tiers (obvious/moderate/subtle) with
      different combinations of fraud signals applied.

Fraud rate is intentionally set to 15% (vs real-world 0.1-2%) for training
convenience. The model's decision threshold must be recalibrated before any
real-world deployment.

Fraud patterns:
    amount_spike    -- transaction is 5-20x the customer's average
    category_shift  -- purchase in a category the customer never uses (crypto, gift cards)
    velocity        -- transaction at unusual early-morning hours (simulates rapid-fire fraud)
    geo_anomaly     -- transaction from a high-risk country different from customer's home
    off_hours       -- transaction between midnight and 5am
"""

import random
import uuid
from datetime import datetime, timedelta
from backend.app.store.customers import CustomerProfile, MERCHANT_CATEGORIES


def generate_legitimate_transactions(customers: list[CustomerProfile], per_customer: int = 30) -> list[dict]:
    """
    Generate realistic legitimate transactions for each customer.

    Adds two types of legitimate noise to prevent the model from
    over-fitting to rigid behavioral patterns:
        - Shopping spree: 17.5% of customers get 3-5 transactions on one day
          (models holiday shopping, bill payment days)
        - Travel period: 20% of customers transact from a different country
          for 7 days (models vacations, business trips)

    Without these, velocity and geo features become unrealistically perfect
    fraud predictors that won't generalize to real data.

    Args:
        customers: List of customer profiles to generate transactions for.
        per_customer: Number of transactions per customer over a 90-day window.

    Returns:
        List of transaction dicts with is_fraud=False and fraud_tier="none".
    """
    transactions = []
    base_date = datetime(2024, 1, 1)

    for customer in customers:
        # 17.5% chance of a shopping spree day
        spree_day = random.randint(0, 89) if random.random() < 0.175 else None
        # 20% chance of a travel period (7 days in a different country)
        travel_start = random.randint(0, 75) if random.random() < 0.20 else None
        travel_country = random.choice(["GB", "DE", "FR", "JP", "AU"]) if travel_start else None

        for i in range(per_customer):
            day_offset = random.randint(0, 89)

            # 80% of transactions happen during business hours (9am-9pm)
            if random.random() < 0.80:
                hour = random.randint(9, 21)
            else:
                hour = random.choice(list(range(0, 9)) + list(range(21, 24)))

            minute = random.randint(0, 59)
            timestamp = base_date + timedelta(days=day_offset, hours=hour, minutes=minute)

            # Amount: gaussian around customer average, std=30% of mean
            amount = max(0.01, random.gauss(
                mu=customer.avg_transaction_amount,
                sigma=customer.avg_transaction_amount * 0.3
            ))

            # 80% from customer's normal categories, 20% somewhere new
            if random.random() < 0.80:
                category = random.choice(customer.primary_categories)
            else:
                category = random.choice(MERCHANT_CATEGORIES)

            # Override timestamp on spree day to cluster transactions
            if spree_day and day_offset == spree_day and i < 5:
                hour = random.randint(10, 20)
                timestamp = base_date + timedelta(days=spree_day, hours=hour, minutes=minute)

            # Use travel country during travel period
            country = customer.country
            if travel_start and travel_start <= day_offset <= travel_start + 7:
                country = travel_country

            transactions.append({
                "transaction_id": f"TX_{str(uuid.uuid4())[:8].upper()}",
                "customer_id": customer.customer_id,
                "amount": round(amount, 2),
                "transaction_type": random.choice(["online_purchase", "pos_purchase", "withdrawal", "recurring"]),
                "merchant_category": category,
                "timestamp": timestamp.isoformat(),
                "is_weekend": timestamp.weekday() >= 5,
                "customer_country": country,
                "is_fraud": False,
                "fraud_tier": "none"
            })

    return transactions


def generate_fraud_transaction(customer: CustomerProfile, tier: str) -> dict:
    """
    Generate a single fraudulent transaction with signals matching the difficulty tier.

    Tier definitions:
        obvious  -- 3-4 signals, always includes amount_spike. Model should catch >95%.
        moderate -- 2 signals, randomly selected. Standard detection challenge.
        subtle   -- 1 signal, only category_shift or geo_anomaly (no amount spike).
                    Tests model limits. 40-70% recall expected and acceptable.

    Amount spike is excluded from subtle tier because an unusual amount alone
    is too easy to detect, inflating recall metrics on what should be hard cases.

    Args:
        customer: The customer profile this fraud is committed against.
        tier: One of "obvious", "moderate", "subtle".

    Returns:
        Transaction dict with is_fraud=True and fraud_tier set to tier.
    """
    base_date = datetime(2024, 1, 1)
    day_offset = random.randint(0, 89)

    # Start from a baseline normal transaction for this customer
    amount = max(0.01, random.gauss(
        mu=customer.avg_transaction_amount,
        sigma=customer.avg_transaction_amount * 0.3
    ))
    category = random.choice(customer.primary_categories)
    hour = random.randint(9, 21)
    country = customer.country

    # Select fraud patterns based on tier
    if tier == "obvious":
        # Always spike the amount, then add 2-3 more signals
        mandatory = ["amount_spike"]
        remaining = random.sample(
            ["category_shift", "velocity", "geo_anomaly", "off_hours"],
            k=random.randint(2, 3)
        )
        patterns = mandatory + remaining
    elif tier == "moderate":
        patterns = random.sample(
            ["amount_spike", "category_shift", "velocity", "geo_anomaly", "off_hours"],
            k=2
        )
    else:  # subtle
        # Only soft signals -- no amount spike so it blends with legitimate transactions
        patterns = random.sample(["category_shift", "geo_anomaly"], k=1)

    # Apply each selected pattern
    for pattern in patterns:
        if pattern == "amount_spike":
            # 5-20x the customer's average
            amount = customer.avg_transaction_amount * random.uniform(5, 20)
        elif pattern == "category_shift":
            # Move to a high-risk category the customer doesn't normally use
            unusual = [c for c in ["cryptocurrency", "gift_cards"] if c not in customer.primary_categories]
            if unusual:
                category = random.choice(unusual)
        elif pattern == "velocity":
            # Early morning hours simulate rapid card-testing before victim notices
            hour = random.randint(0, 3)
        elif pattern == "geo_anomaly":
            # High-risk countries commonly associated with card fraud
            country = random.choice(["NG", "CN", "BR"])
        elif pattern == "off_hours":
            hour = random.randint(0, 5)

    timestamp = base_date + timedelta(days=day_offset, hours=hour, minutes=random.randint(0, 59))

    return {
        "transaction_id": f"TX_{str(uuid.uuid4())[:8].upper()}",
        "customer_id": customer.customer_id,
        "amount": round(amount, 2),
        "transaction_type": random.choice(["online_purchase", "transfer", "withdrawal"]),
        "merchant_category": category,
        "timestamp": timestamp.isoformat(),
        "is_weekend": timestamp.weekday() >= 5,
        "customer_country": country,
        "is_fraud": True,
        "fraud_tier": tier
    }


def generate_all_fraud(customers: list[CustomerProfile], n_fraud: int = 1500) -> list[dict]:
    """
    Generate n_fraud fraudulent transactions distributed across difficulty tiers.

    Distribution: 40% obvious, 40% moderate, 20% subtle.
    This mirrors a realistic threat landscape where most fraud has clear signals
    but a meaningful portion is designed to evade detection.

    Args:
        customers: Pool of customer profiles to sample from.
        n_fraud: Total number of fraud transactions to generate.

    Returns:
        Shuffled list of fraud transaction dicts.
    """
    tiers = (
        ["obvious"] * int(n_fraud * 0.4) +
        ["moderate"] * int(n_fraud * 0.4) +
        ["subtle"] * int(n_fraud * 0.2)
    )
    random.shuffle(tiers)
    transactions = []
    for tier in tiers:
        customer = random.choice(customers)
        transactions.append(generate_fraud_transaction(customer, tier))
    return transactions

class TransactionStore:
    """
    In-memory store for transaction history, loaded from the dataset CSV at startup.

    Organizes transactions by customer_id for fast per-customer lookups.
    Used by the behavioral analyzer and transaction history tool to fetch
    a customer's recent activity.

    In production this would be a database query with proper indexing.
    The interface is designed to make that swap easy.

    Usage:
        store = TransactionStore()
        recent = store.get_recent("CUST_ABC123", limit=10)
    """

    def __init__(self, transactions_path: str = "backend/data/transactions.csv"):
        """
        Load all transactions from CSV and index by customer_id.

        Sorts each customer's transactions by timestamp descending so
        get_recent() always returns the most recent first without re-sorting.
        """
        import pandas as pd
        df = pd.read_csv(transactions_path, parse_dates=["timestamp"])
        df = df.sort_values("timestamp", ascending=False)

        self._store: dict[str, list[dict]] = {}
        for _, row in df.iterrows():
            cid = row["customer_id"]
            if cid not in self._store:
                self._store[cid] = []
            self._store[cid].append(row.to_dict())

        print(f"TransactionStore loaded {len(df)} transactions for {len(self._store)} customers")

    def get_recent(self, customer_id: str, limit: int = 10) -> list[dict]:
        """
        Fetch the most recent transactions for a customer.

        Args:
            customer_id: The customer to look up.
            limit: Maximum number of transactions to return.

        Returns:
            List of transaction dicts sorted newest first.
            Empty list if customer not found.
        """
        return self._store.get(customer_id, [])[:limit]

    def get_stats(self, customer_id: str) -> dict:
        """
        Compute behavioral statistics from a customer's full transaction history.

        Used by the behavioral analyzer to establish baselines for anomaly detection.

        Returns:
            Dict with avg_amount, max_amount, common_categories, transaction_count.
            None if customer not found.
        """
        txns = self._store.get(customer_id, [])
        if not txns:
            return None

        amounts = [t["amount"] for t in txns]
        categories = [t["merchant_category"] for t in txns]

        from collections import Counter
        common_categories = [cat for cat, _ in Counter(categories).most_common(3)]

        return {
            "transaction_count": len(txns),
            "avg_amount": round(sum(amounts) / len(amounts), 2),
            "max_amount": round(max(amounts), 2),
            "common_categories": common_categories
        }