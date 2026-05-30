"""
Dataset generation script for fraud detection model training.

Run this script once to produce the training CSV:
    python -m backend.data.generate_dataset

Output:
    backend/data/transactions.csv       -- ~10,000 labeled transactions
    backend/data/customer_profiles.json -- customer profiles used to generate them
    backend/data/train.csv              -- 80% of transactions for training
    backend/data/test.csv               -- 20% of transactions for evaluation

Fraud rate is intentionally 15% vs real-world 0.1-2%.
The model's decision threshold must be recalibrated before production use.
"""

import json
import random
import pandas as pd
from dataclasses import asdict
from sklearn.model_selection import train_test_split
from backend.app.store.customers import generate_customer_profiles
from backend.app.store.transactions import generate_legitimate_transactions, generate_all_fraud


def generate_dataset(
    n_customers: int = 500,
    per_customer: int = 17,
    n_fraud: int = 1500,
    output_path: str = "backend/data/transactions.csv"
) -> tuple[pd.DataFrame, list]:
    """
    Generate the full labeled transaction dataset and save to CSV.

    Also saves customer profiles to JSON so feature engineering at training
    and inference time uses the exact same profiles that generated the data.
    Regenerating profiles would create new random IDs that don't match the CSV.

    Args:
        n_customers: Number of fictional customers to create.
        per_customer: Legitimate transactions per customer.
            17 * 500 = 8,500 legitimate transactions.
        n_fraud: Total fraudulent transactions to generate.
        output_path: Where to save the main transactions CSV.

    Returns:
        Tuple of (full DataFrame, list of CustomerProfile instances).
    """
    print("Generating customer profiles...")
    customers = generate_customer_profiles(n_customers)

    # Save profiles immediately so they're always in sync with the transactions
    profiles_path = output_path.replace("transactions.csv", "customer_profiles.json")
    with open(profiles_path, "w") as f:
        json.dump([asdict(c) for c in customers], f, indent=2)
    print(f"Saved customer profiles to {profiles_path}")

    print("Generating legitimate transactions...")
    legitimate = generate_legitimate_transactions(customers, per_customer=per_customer)

    print("Generating fraudulent transactions...")
    fraud = generate_all_fraud(customers, n_fraud=n_fraud)

    print("Combining and shuffling...")
    all_transactions = legitimate + fraud
    random.shuffle(all_transactions)

    df = pd.DataFrame(all_transactions)

    # Sanity checks before saving
    print(f"\nDataset summary:")
    print(f"  Total transactions : {len(df)}")
    print(f"  Legitimate         : {(~df['is_fraud']).sum()}")
    print(f"  Fraudulent         : {df['is_fraud'].sum()}")
    print(f"  Fraud rate         : {df['is_fraud'].mean():.1%}")
    print(f"\nFraud tier breakdown:")
    print(df["fraud_tier"].value_counts().to_string())

    df.to_csv(output_path, index=False)
    print(f"\nSaved to {output_path}")

    return df, customers


def split_dataset(
    df: pd.DataFrame,
    test_size: float = 0.2,
    output_dir: str = "backend/data"
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split the dataset into train and test sets with stratification.

    Stratification ensures both sets maintain the same fraud rate (~15%).
    Without it, random splitting could produce a test set with 5% or 25%
    fraud by chance, giving misleading evaluation results.

    random_state=42 ensures the same split every run for reproducibility.
    Pick any number, just be consistent across experiments.

    Args:
        df: The full labeled transaction DataFrame.
        test_size: Fraction of data reserved for testing. 0.2 = 80/20 split.
        output_dir: Where to save train.csv and test.csv.

    Returns:
        Tuple of (train_df, test_df).
    """
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        stratify=df["is_fraud"],
        random_state=42
    )

    train_df.to_csv(f"{output_dir}/train.csv", index=False)
    test_df.to_csv(f"{output_dir}/test.csv", index=False)

    print(f"\nTrain set: {len(train_df)} transactions, fraud rate: {train_df['is_fraud'].mean():.1%}")
    print(f"Test set:  {len(test_df)} transactions, fraud rate: {test_df['is_fraud'].mean():.1%}")

    # Verify no transaction appears in both sets
    overlap = set(train_df["transaction_id"]) & set(test_df["transaction_id"])
    print(f"ID overlap between sets: {len(overlap)} (should be 0)")

    return train_df, test_df


if __name__ == "__main__":
    df, customers = generate_dataset()
    split_dataset(df)