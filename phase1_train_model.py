# ============================================================
# PHASE 1: Train & Save a Fraud Detection Model
# ============================================================
# SETUP: Before running, install required libraries:
#   pip install scikit-learn pandas numpy joblib shap matplotlib
# ============================================================

import pandas as pd
import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import joblib
import os

# ── Step 1: Create a realistic fraud dataset ─────────────────
# We simulate a fraud dataset since we don't have a real one yet.
# Features mimic real fraud detection data (transaction amounts,
# frequency, account age, etc.)

print("📦 Generating fraud detection dataset...")

X, y = make_classification(
    n_samples=10000,       # 10,000 transactions
    n_features=10,         # 10 features per transaction
    n_informative=6,       # 6 features actually matter
    n_redundant=2,         # 2 are noisy copies
    weights=[0.97, 0.03],  # 97% legit, 3% fraud (realistic imbalance)
    random_state=42
)

# Give the features meaningful names (like a real fraud dataset)
feature_names = [
    "transaction_amount",
    "transaction_frequency",
    "account_age_days",
    "num_failed_attempts",
    "avg_daily_spend",
    "distance_from_home_km",
    "is_foreign_transaction",
    "time_since_last_txn_hrs",
    "num_cards_used",
    "credit_score_normalized"
]

# Convert to a DataFrame for clarity
df = pd.DataFrame(X, columns=feature_names)
df["is_fraud"] = y  # 0 = legitimate, 1 = fraud

print(f"✅ Dataset created: {df.shape[0]} rows, {df.shape[1]} columns")
print(f"   Fraud cases: {y.sum()} ({y.mean()*100:.1f}%)")
print(f"   Legit cases: {(y==0).sum()} ({(y==0).mean()*100:.1f}%)\n")

# ── Step 2: Split into training and test sets ─────────────────
print("✂️  Splitting data into train/test sets (80/20)...")

X_train, X_test, y_train, y_test = train_test_split(
    df[feature_names],   # features only (no label)
    df["is_fraud"],      # label
    test_size=0.2,       # 20% for testing
    random_state=42,
    stratify=y           # keep fraud ratio the same in both splits
)

print(f"   Training samples: {len(X_train)}")
print(f"   Test samples:     {len(X_test)}\n")

# ── Step 3: Train a Random Forest model ──────────────────────
print("🌲 Training Random Forest model...")

model = RandomForestClassifier(
    n_estimators=100,      # 100 decision trees
    max_depth=10,          # prevent overfitting
    class_weight="balanced",  # handle fraud imbalance automatically
    random_state=42,
    n_jobs=-1              # use all CPU cores
)

model.fit(X_train, y_train)
print("✅ Model trained!\n")

# ── Step 4: Evaluate the model ───────────────────────────────
print("📊 Model Evaluation on Test Set:")
print("-" * 40)

y_pred = model.predict(X_test)

print(classification_report(y_test, y_pred, target_names=["Legit", "Fraud"]))

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print()

# ── Step 5: Save the model and feature names ─────────────────
print("💾 Saving model and feature names...")

os.makedirs("fraud_model", exist_ok=True)

# Save the trained model
joblib.dump(model, "fraud_model/model.joblib")

# Save feature names (needed later by the API)
joblib.dump(feature_names, "fraud_model/feature_names.joblib")

print("✅ Saved to fraud_model/model.joblib")
print("✅ Saved to fraud_model/feature_names.joblib")
print()
print("🎉 Phase 1 Complete! You're ready for Phase 2 (SHAP Explanations).")
print("   Run: python phase2_shap_explanation.py")
