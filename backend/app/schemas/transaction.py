"""
Transaction input schema for the fraud detection system.

This is the entry point for all data flowing through the system.
Every transaction submitted to the API is validated against this schema
before any analysis begins. Invalid transactions are rejected immediately.
"""

from enum import Enum
from datetime import datetime
from pydantic import BaseModel, Field


class TransactionType(Enum):
    """
    Supported transaction types in the payment system.
    
    Using an enum instead of a free string prevents invalid types
    from reaching the analysis pipeline. Any value not in this list
    raises a ValidationError at the boundary.
    """
    online_purchase = "online_purchase"
    transfer = "transfer"
    withdrawal = "withdrawal"
    recurring = "recurring"
    pos_purchase = "pos_purchase"


class Transaction(BaseModel):
    """
    Represents a single financial transaction submitted for fraud analysis.

    All fields are required. The schema mirrors what a real payment processor
    would send, with validation constraints that catch bad data early.

    Fields:
        transaction_id: Unique identifier for this transaction.
        customer_id: References the customer in the data store.
            Used to fetch behavioral history and spending profile.
        amount: Transaction value in USD. Must be positive.
        transaction_type: Category of payment action (see TransactionType).
        merchant_category: Type of merchant (grocery, electronics, etc.).
            Compared against customer's primary categories to detect anomalies.
        timestamp: When the transaction occurred (UTC).
            Used to extract time-based features (hour, is_weekend, is_night).
        is_weekend: Whether the transaction occurred on a Saturday or Sunday.
            Stored explicitly for simplicity. Alternative is computing from
            timestamp, but the data generator sets this field directly.
        customer_country: 2-letter ISO country code of where the transaction
            occurred. Compared against customer's home country to detect
            geographic anomalies.
    """
    transaction_id: str
    customer_id: str
    amount: float = Field(..., gt=0, description="Transaction amount in USD, must be positive")
    transaction_type: TransactionType
    merchant_category: str
    timestamp: datetime
    is_weekend: bool
    customer_country: str = Field(..., min_length=2, max_length=2, description="ISO 3166-1 alpha-2 country code")