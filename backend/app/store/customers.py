"""
Customer profile generation for synthetic fraud detection training data.

Profiles represent fictional bank customers with realistic spending patterns.
Used by the transaction generator to create behavior-consistent transactions.
"""

import json
import random
import uuid
from dataclasses import dataclass

# Merchant categories available across the system
MERCHANT_CATEGORIES = [
    "grocery", "electronics", "restaurant", "gas_station",
    "clothing", "pharmacy", "travel", "entertainment",
    "utilities", "gift_cards", "cryptocurrency"
]

# Countries weighted toward US since most synthetic customers are US-based
COUNTRIES = ["US", "GB", "CA", "AU", "DE", "FR", "JP", "BR", "NG", "CN"]
COUNTRY_WEIGHTS = [40, 15, 10, 8, 6, 6, 5, 4, 3, 3]


@dataclass
class CustomerProfile:
    """
    Represents a fictional bank customer with stable spending habits.
    
    avg_transaction_amount: log-normal distributed, median ~$33.
        Used as baseline to detect amount anomalies at inference time.
    primary_categories: 2-3 merchant types the customer normally uses.
        Purchases outside this list are flagged as category anomalies.
    transaction_frequency: transactions per month, used to detect velocity bursts.
    """
    customer_id: str
    avg_transaction_amount: float
    transaction_frequency: int
    primary_categories: list[str]
    country: str
    account_age_days: int


def generate_customer_profiles(n: int = 500) -> list[CustomerProfile]:
    """
    Generate n fictional customer profiles with realistic spending distributions.
    
    Uses log-normal distribution for amounts so most customers spend modestly
    ($20-100) while a few spend significantly more -- matching real-world patterns.
    A normal distribution would produce negative amounts and unrealistic symmetry.
    
    Args:
        n: Number of customer profiles to generate. 500 gives enough diversity
           for meaningful behavioral analysis without bloating the dataset.
    
    Returns:
        List of CustomerProfile instances ready for transaction generation.
    """
    customers = []
    for _ in range(n):
        # mu=3.5, sigma=1.0 gives median ~$33, range $2-$600
        avg_amount = random.lognormvariate(mu=3.5, sigma=1.0)
        customers.append(CustomerProfile(
            customer_id=f"CUST_{str(uuid.uuid4())[:8].upper()}",
            avg_transaction_amount=round(avg_amount, 2),
            transaction_frequency=random.randint(5, 30),
            primary_categories=random.sample(MERCHANT_CATEGORIES, k=random.randint(2, 3)),
            country=random.choices(COUNTRIES, weights=COUNTRY_WEIGHTS)[0],
            account_age_days=random.randint(30, 1800)
        ))
    return customers

def load_customer_profiles(path: str = "backend/data/customer_profiles.json") -> dict:
    """
    Load saved customer profiles from disk and return as a lookup dict.
    
    Returns dict keyed by customer_id for O(1) lookup during feature engineering.
    Always use this instead of regenerating profiles -- regenerating creates
    new random IDs that won't match transactions already saved to CSV.
    """
    with open(path) as f:
        data = json.load(f)
    return {
        d["customer_id"]: CustomerProfile(**d)
        for d in data
    }

class CustomerStore:
    """
    In-memory store for customer profiles, loaded from disk at startup.

    Provides O(1) lookup by customer_id. In production this would be
    replaced by a PostgreSQL or Redis query, but the interface stays the same.

    Usage:
        store = CustomerStore()
        profile = store.get("CUST_ABC123")
    """

    def __init__(self, profiles_path: str = "backend/data/customer_profiles.json"):
        """Load all customer profiles into memory at initialization."""
        self._store = load_customer_profiles(profiles_path)
        print(f"CustomerStore loaded {len(self._store)} profiles")

    def get(self, customer_id: str) -> CustomerProfile | None:
        """
        Fetch a customer profile by ID.

        Returns None if the customer doesn't exist rather than raising
        an exception -- callers should handle the None case explicitly.
        """
        return self._store.get(customer_id)

    def all_ids(self) -> list[str]:
        """Return all customer IDs in the store."""
        return list(self._store.keys())