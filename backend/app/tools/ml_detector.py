"""
Feature engineering and ML model training for fraud detection.

This module has two responsibilities:
    1. Feature engineering -- transforms raw transactions into numeric signals
       the model can learn from. The same code runs at training time and
       inference time to guarantee consistency.
    2. Model training -- fits a LightGBM classifier on the engineered features,
       evaluates it by fraud tier, and saves all artifacts to disk.

Feature categories:
    Amount features    -- raw amount, log-scaled amount, round number detection
    Time features      -- hour of day, weekend flag, night flag
    Behavioral features -- amount vs customer average, new category detection,
                          transaction velocity (last hour, last day)
    Gap features       -- days since last transaction

Why LightGBM:
    Fast training, handles mixed data types, works well on imbalanced data,
    and natively supports SHAP explanations. For tabular data at this scale
    it consistently outperforms neural networks with less tuning.
"""

import json
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
import lightgbm as lgb
from sklearn.metrics import precision_score, recall_score, roc_auc_score, f1_score, confusion_matrix
from backend.app.store.customers import load_customer_profiles
import shap
from datetime import datetime
from langchain_core.tools import tool
from backend.app.schemas.decision import RiskFactor, Severity, RiskFactorSource


# These must match exactly between training and inference.
# If you add a feature here, add it in prepare_features() too.
FEATURE_COLUMNS = [
    "amount",
    "log_amount",
    "is_round_amount",
    "hour_of_day",
    "is_weekend",
    "is_night",
    "amount_vs_avg_ratio",
    "is_new_category",
    "days_since_last_txn",
    "txn_count_last_hour",
    "txn_count_last_day",
]


def engineer_features(df: pd.DataFrame, customer_profiles: dict) -> pd.DataFrame:
    """
    Transform raw transaction DataFrame into model-ready feature matrix.

    Must be called with the full dataset so velocity features (txn_count_last_hour,
    txn_count_last_day) can be computed from transaction history per customer.
    For single-transaction inference, use prepare_features() instead.

    Args:
        df: Raw transaction DataFrame from generate_dataset().
        customer_profiles: Dict mapping customer_id to CustomerProfile.
            Used to compute amount_vs_avg_ratio and is_new_category.

    Returns:
        DataFrame with all FEATURE_COLUMNS added. Original columns preserved.
    """
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values(["customer_id", "timestamp"]).reset_index(drop=True)

    # Amount features
    df["log_amount"] = np.log1p(df["amount"])  # log1p = log(x+1), avoids log(0)
    df["is_round_amount"] = ((df["amount"] % 100 == 0) | (df["amount"] % 50 == 0)).astype(int)

    # Time features
    df["hour_of_day"] = df["timestamp"].dt.hour
    df["is_weekend"] = df["is_weekend"].astype(int)
    df["is_night"] = ((df["hour_of_day"] < 6) | (df["hour_of_day"] >= 22)).astype(int)

    # Behavioral features -- require customer profile lookup
    def get_avg_amount(row):
        profile = customer_profiles.get(row["customer_id"])
        return profile.avg_transaction_amount if profile else row["amount"]

    def get_is_new_category(row):
        profile = customer_profiles.get(row["customer_id"])
        if not profile:
            return 0
        return int(row["merchant_category"] not in profile.primary_categories)

    df["amount_vs_avg_ratio"] = df.apply(
        lambda row: row["amount"] / get_avg_amount(row), axis=1
    )
    df["is_new_category"] = df.apply(get_is_new_category, axis=1)

    # Gap feature -- days since this customer's previous transaction
    df["days_since_last_txn"] = (
        df.groupby("customer_id")["timestamp"]
        .diff()
        .dt.total_seconds()
        .div(86400)  # convert seconds to days
        .fillna(0)
    )

    # Velocity features -- transaction count in rolling time windows per customer
    df["txn_count_last_hour"] = 0
    df["txn_count_last_day"] = 0

    for customer_id, group in df.groupby("customer_id"):
        idx = group.index
        timestamps = group["timestamp"]
        for i, (pos, ts) in enumerate(zip(idx, timestamps)):
            past = timestamps[idx[:i]]
            df.at[pos, "txn_count_last_hour"] = int(((ts - past).dt.total_seconds() < 3600).sum())
            df.at[pos, "txn_count_last_day"] = int(((ts - past).dt.total_seconds() < 86400).sum())

    return df


def prepare_features(transaction: dict, customer_profile) -> pd.DataFrame:
    """
    Transform a single transaction into the feature vector expected by the model.

    This is the inference-time counterpart to engineer_features(). It must
    produce the exact same features in the exact same order as FEATURE_COLUMNS.

    Velocity features (txn_count_last_hour, txn_count_last_day) are passed
    in via the transaction dict since we need historical data to compute them.
    The behavioral analyzer tool computes these before calling the ML model.

    Args:
        transaction: Dict with all Transaction fields plus velocity counts.
        customer_profile: CustomerProfile instance for this customer.

    Returns:
        DataFrame of shape (1, len(FEATURE_COLUMNS)) ready for model.predict().
    """
    ts = datetime.fromisoformat(transaction["timestamp"].replace("Z", "+00:00"))
    hour = ts.hour
    amount = transaction["amount"]

    features = {
        "amount": amount,
        "log_amount": np.log1p(amount),
        "is_round_amount": int(amount % 100 == 0 or amount % 50 == 0),
        "hour_of_day": hour,
        "is_weekend": int(transaction.get("is_weekend", False)),
        "is_night": int(hour < 6 or hour >= 22),
        "amount_vs_avg_ratio": amount / customer_profile.avg_transaction_amount,
        "is_new_category": int(
            transaction["merchant_category"] not in customer_profile.primary_categories
        ),
        "days_since_last_txn": transaction.get("days_since_last_txn", 0),
        "txn_count_last_hour": transaction.get("txn_count_last_hour", 0),
        "txn_count_last_day": transaction.get("txn_count_last_day", 0),
    }

    return pd.DataFrame([[features[col] for col in FEATURE_COLUMNS]], columns=FEATURE_COLUMNS)


def train_model(
    train_path: str = "backend/data/train.csv",
    test_path: str = "backend/data/test.csv",
    model_output_dir: str = "backend/models"
) -> None:
    """
    Train a LightGBM fraud classifier and save all artifacts to disk.

    Training process:
        1. Load train/test CSVs and engineer features
        2. Fit LightGBM with class_weight='balanced' to handle fraud imbalance
        3. Evaluate overall metrics and per-tier recall
        4. Compute and print SHAP values for 5 sample transactions
        5. Save model, feature config, and metadata to backend/models/

    Saved artifacts:
        fraud_model.pkl       -- trained LightGBM model
        feature_config.json   -- feature names and order (must match inference)
        model_metadata.json   -- metrics, hyperparameters, training date

    Args:
        train_path: Path to train.csv from generate_dataset.
        test_path: Path to test.csv from generate_dataset.
        model_output_dir: Directory to save model artifacts.
    """

    print("Loading data...")
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    customer_map = load_customer_profiles()

    print("Engineering features...")
    train_df = engineer_features(train_df, customer_map)
    test_df = engineer_features(test_df, customer_map)

    X_train = train_df[FEATURE_COLUMNS]
    y_train = train_df["is_fraud"].astype(int)
    X_test = test_df[FEATURE_COLUMNS]
    y_test = test_df["is_fraud"].astype(int)

    print("Training LightGBM...")
    model = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=150,
        max_depth=7,
        learning_rate=0.05,
        class_weight="balanced",
        random_state=42,
        verbose=-1
    )
    model.fit(X_train, y_train)

    # Evaluate overall metrics
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)
    f1 = f1_score(y_test, y_pred)

    print(f"\nOverall metrics:")
    print(f"  Precision : {precision:.3f}  (target > 0.70)")
    print(f"  Recall    : {recall:.3f}  (target > 0.85)")
    print(f"  ROC-AUC   : {auc:.3f}  (target > 0.85)")
    print(f"  F1        : {f1:.3f}  (target > 0.80)")
    print(f"\nConfusion matrix:")
    print(confusion_matrix(y_test, y_pred))

    # Per-tier recall
    print(f"\nPer-tier recall:")
    for tier in ["obvious", "moderate", "subtle"]:
        mask = test_df["fraud_tier"] == tier
        if mask.sum() == 0:
            continue
        tier_recall = recall_score(y_test[mask], y_pred[mask])
        print(f"  {tier:10s} : {tier_recall:.3f}  (n={mask.sum()})")

    # SHAP explanations for 5 fraud cases
    print(f"\nSHAP explanations for 5 fraud cases:")
    explainer = shap.TreeExplainer(model)
    fraud_samples = X_test[y_test == 1].head(5)
    shap_values = explainer.shap_values(fraud_samples)

    # LightGBM returns shap_values as array for binary classification
    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    for i in range(len(fraud_samples)):
        print(f"\n  Transaction {i+1} -- fraud prob: {y_prob[y_test[y_test==1].index[:5][i]]:.3f}")
        contributions = sorted(
            zip(FEATURE_COLUMNS, shap_values[i]),
            key=lambda x: abs(x[1]),
            reverse=True
        )
        for feat, val in contributions[:4]:
            direction = "toward fraud" if val > 0 else "toward legit"
            print(f"    {val:+.3f}  {feat} ({direction})")

    # Save artifacts
    Path(model_output_dir).mkdir(exist_ok=True)

    joblib.dump(model, f"{model_output_dir}/fraud_model.pkl")

    with open(f"{model_output_dir}/feature_config.json", "w") as f:
        json.dump({"feature_columns": FEATURE_COLUMNS}, f, indent=2)

    metadata = {
        "trained_at": datetime.now().isoformat(),
        "n_estimators": 150,
        "max_depth": 7,
        "learning_rate": 0.05,
        "metrics": {
            "precision": round(precision, 3),
            "recall": round(recall, 3),
            "roc_auc": round(auc, 3),
            "f1": round(f1, 3)
        }
    }
    with open(f"{model_output_dir}/model_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nArtifacts saved to {model_output_dir}/")

# Module-level cache so the model loads once and stays in memory
_model_cache = None
_explainer_cache = None


def load_model(model_dir: str = "backend/models"):
    """
    Load the trained LightGBM model and SHAP explainer from disk.

    Uses module-level caching so the model is only loaded once per process.
    Loading from disk on every inference call would add ~200ms per request.

    Returns:
        Tuple of (LGBMClassifier, TreeExplainer).
    """
    global _model_cache, _explainer_cache
    if _model_cache is None:
        import shap
        _model_cache = joblib.load(f"{model_dir}/fraud_model.pkl")
        _explainer_cache = shap.TreeExplainer(_model_cache)
    return _model_cache, _explainer_cache


def predict_with_shap(transaction: dict, customer_profile) -> dict:
    """
    Run fraud inference on a single transaction and explain the prediction.

    Combines model.predict_proba() with SHAP TreeExplainer to produce
    both a probability score and feature-level explanations in one call.
    The explanations are mapped to RiskFactor objects using the schema
    from Module 1.

    Args:
        transaction: Transaction dict with all required fields plus
            velocity counts (txn_count_last_hour, txn_count_last_day).
        customer_profile: CustomerProfile instance for this customer.

    Returns:
        Dict containing fraud_probability, threshold, is_above_threshold,
        and top_risk_factors as a list of RiskFactor objects.
    """
    import shap
    import warnings

    model, explainer = load_model()
    features = prepare_features(transaction, customer_profile)

    # Get fraud probability (index 1 = fraud class)
    fraud_probability = float(model.predict_proba(features)[0][1])
    threshold = 0.5
    is_above_threshold = fraud_probability >= threshold

    # Compute SHAP values -- suppress the LightGBM format change warning
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        shap_values = explainer.shap_values(features)

    # Handle LightGBM's shap output format (list for binary classification)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    # Map SHAP values to RiskFactor objects
    contributions = list(zip(FEATURE_COLUMNS, shap_values[0], features.iloc[0]))
    contributions.sort(key=lambda x: abs(x[1]), reverse=True)

    risk_factors = []
    for feat_name, shap_val, feat_value in contributions[:5]:
        # Only include features that actually pushed toward fraud
        if shap_val <= 0:
            continue

        # Map contribution magnitude to severity
        abs_val = abs(shap_val)
        if abs_val > 2.0:
            severity = Severity.critical
        elif abs_val > 1.0:
            severity = Severity.high
        elif abs_val > 0.3:
            severity = Severity.medium
        else:
            severity = Severity.low

        # Normalize SHAP value to 0-1 contribution score
        contribution_score = min(1.0, abs_val / 5.0)

        risk_factors.append(RiskFactor(
            factor_name=feat_name,
            severity=severity,
            description=f"{feat_name} value {feat_value:.3f} contributed {shap_val:+.3f} toward fraud",
            contribution_score=round(contribution_score, 3),
            source=RiskFactorSource.ml_model
        ))

    return {
        "fraud_probability": round(fraud_probability, 4),
        "threshold": threshold,
        "is_above_threshold": is_above_threshold,
        "top_risk_factors": [rf.model_dump(mode="json") for rf in risk_factors]
    }


@tool
def ml_fraud_detector(transaction: dict, customer_profile: dict) -> dict:
    """
    Analyze a transaction using the trained LightGBM fraud detection model.

    This tool scores a transaction against patterns learned from historical
    fraud data and returns a probability score with SHAP-based explanations
    showing which features drove the prediction.

    Use this as the FIRST step when investigating any transaction. The
    fraud_probability and top_risk_factors provide the objective ML evidence
    that your reasoning should build on.

    Args:
        transaction: Dict containing all transaction fields:
            - transaction_id, customer_id, amount, transaction_type
            - merchant_category, timestamp, is_weekend, customer_country
            - txn_count_last_hour (int): transactions by this customer in last hour
            - txn_count_last_day (int): transactions by this customer in last 24h
            - days_since_last_txn (float): days since previous transaction
        customer_profile: Dict containing customer baseline data:
            - customer_id, avg_transaction_amount, primary_categories
            - country, account_age_days, transaction_frequency

    Returns:
        Dict with:
            - fraud_probability (float 0-1): higher means more likely fraud
            - threshold (float): decision boundary (0.5)
            - is_above_threshold (bool): True if model predicts fraud
            - top_risk_factors (list): SHAP-based evidence items, each with
              factor_name, severity, description, contribution_score, source

    Example:
        fraud_probability: 0.87 with amount_vs_avg_ratio as top factor means
        the transaction amount is unusually high for this specific customer.
    """
    from backend.app.store.customers import CustomerProfile
    profile = CustomerProfile(**customer_profile)
    return predict_with_shap(transaction, profile)