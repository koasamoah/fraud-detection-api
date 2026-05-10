# ============================================================
# PHASE 2: Explainable AI with SHAP
# ============================================================
# SHAP (SHapley Additive exPlanations) explains WHY the model
# makes each prediction. For each transaction, SHAP tells us:
#   - Which features pushed the prediction toward FRAUD
#   - Which features pushed it toward LEGIT
#   - How much each feature contributed
# ============================================================
# Run this from your fraud_detection folder with venv active:
#   python phase2_shap_explanation.py
# ============================================================

import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

print("🔍 Loading saved model...")

# ── Step 1: Reload the saved model & feature names ───────────
model        = joblib.load("fraud_model/model.joblib")
feature_names = joblib.load("fraud_model/feature_names.joblib")

print("✅ Model loaded!\n")

# ── Step 2: Recreate the same dataset (same random_state=42) ─
# We use the exact same settings as Phase 1 so the data matches
print("📦 Recreating dataset...")

X, y = make_classification(
    n_samples=10000,
    n_features=10,
    n_informative=6,
    n_redundant=2,
    weights=[0.97, 0.03],
    random_state=42
)

df = pd.DataFrame(X, columns=feature_names)
df["is_fraud"] = y

X_train, X_test, y_train, y_test = train_test_split(
    df[feature_names], df["is_fraud"],
    test_size=0.2, random_state=42, stratify=y
)

print(f"✅ Dataset ready — using {len(X_test)} test samples\n")

# ── Step 3: Create SHAP Explainer ────────────────────────────
# TreeExplainer is optimized for tree-based models like Random Forest
print("⚙️  Building SHAP explainer (this may take 30-60 seconds)...")

explainer = shap.TreeExplainer(model)

# Compute SHAP values for the test set
# shap_values shape: [n_samples, n_features, n_classes]
shap_values = explainer.shap_values(X_test)

print("✅ SHAP values computed!\n")

# ── Step 4: Global Explanation — Feature Importance ──────────
# This shows which features matter MOST across ALL transactions
print("📊 Plotting global feature importance (Summary Plot)...")

plt.figure()
shap.summary_plot(
    shap_values[:, :, 1],  # index 1 = FRAUD class
    X_test,
    feature_names=feature_names,
    plot_type="bar",        # bar chart of average importance
    show=False
)
plt.title("Global Feature Importance for Fraud Detection")
plt.tight_layout()
plt.savefig("fraud_model/shap_global_importance.png", dpi=150)
plt.close()
print("✅ Saved: fraud_model/shap_global_importance.png\n")

# ── Step 5: Detailed SHAP Beeswarm Plot ──────────────────────
# Shows HOW each feature affects predictions (not just how much)
# Red = high feature value, Blue = low feature value
print("📊 Plotting SHAP beeswarm plot...")

plt.figure()
shap.summary_plot(
    shap_values[:, :, 1],  # FRAUD class
    X_test,
    feature_names=feature_names,
    show=False
)
plt.title("SHAP Beeswarm — How Features Drive Fraud Predictions")
plt.tight_layout()
plt.savefig("fraud_model/shap_beeswarm.png", dpi=150)
plt.close()
print("✅ Saved: fraud_model/shap_beeswarm.png\n")

# ── Step 6: Explain a Single Transaction ─────────────────────
# Pick one FRAUD case and explain exactly why it was flagged
print("🔎 Explaining a single fraud transaction...")

# Find the index of the first actual fraud case in test set
fraud_indices = y_test[y_test == 1].index
first_fraud_idx = fraud_indices[0]

# Get its position in X_test (SHAP uses positional index)
fraud_position = list(X_test.index).index(first_fraud_idx)

# Get the transaction data
single_transaction = X_test.iloc[[fraud_position]]
single_shap_values = shap_values[fraud_position, :, 1]

print(f"\n   Transaction features:")
for name, value, shap_val in zip(feature_names,
                                   single_transaction.values[0],
                                   single_shap_values):
    direction = "⬆️ toward FRAUD" if shap_val > 0 else "⬇️ toward LEGIT"
    print(f"   {name:<35} value={value:+.3f}  SHAP={shap_val:+.4f}  {direction}")

# Waterfall plot — best for single transaction explanation
print("\n📊 Plotting single transaction waterfall plot...")

shap_explanation = shap.Explanation(
    values=single_shap_values,
    base_values=explainer.expected_value[1],
    data=single_transaction.values[0],
    feature_names=feature_names
)

plt.figure()
shap.plots.waterfall(shap_explanation, show=False)
plt.title("Why was this transaction flagged as FRAUD?")
plt.tight_layout()
plt.savefig("fraud_model/shap_single_transaction.png", dpi=150, bbox_inches="tight")
plt.close()
print("✅ Saved: fraud_model/shap_single_transaction.png\n")

# ── Step 7: Summary ──────────────────────────────────────────
print("=" * 50)
print("🎉 Phase 2 Complete! Check your fraud_model/ folder:")
print("   📊 shap_global_importance.png  — top features overall")
print("   📊 shap_beeswarm.png           — how features drive fraud")
print("   📊 shap_single_transaction.png — why ONE transaction was flagged")
print()
print("🔜 Next: Phase 3 — Build a FastAPI that returns predictions")
print("         + SHAP explanations in one API call!")
print("=" * 50)
