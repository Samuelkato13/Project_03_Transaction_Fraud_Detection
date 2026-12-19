
# ==========================================
# PROJECT 03: TRANSACTION FRAUD DETECTION
# SCRIPT 08: THRESHOLD OPTIMIZATION
# ==========================================

import os
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# ==========================================
# 1. LOAD DATA
# ==========================================

base_path = (
    "C:/Users/1/Desktop/DataScience_Portfolio/"
    "Project_03_Transaction_Fraud_Detection"
)

df = pd.read_csv(
    os.path.join(base_path, "data", "transactions_engineered.csv")
)

X = df.drop("isFraud", axis=1)
y = df["isFraud"]

# Recreate the original test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# ==========================================
# 2. LOAD RANDOM FOREST MODEL
# ==========================================

model_path = os.path.join(
    base_path, "models", "random_forest.pkl"
)

model = joblib.load(model_path)

# Get fraud probabilities
fraud_probabilities = model.predict_proba(X_test)[:, 1]

# ==========================================
# 3. TEST DIFFERENT THRESHOLDS
# ==========================================

thresholds = [
    0.05, 0.10, 0.15, 0.20, 0.25,
    0.30, 0.35, 0.40, 0.45, 0.50,
    0.55, 0.60, 0.65, 0.70, 0.75,
    0.80, 0.85, 0.90, 0.95
]

results = []

for threshold in thresholds:

    predictions = (
        fraud_probabilities >= threshold
    ).astype(int)

    precision = precision_score(
        y_test, predictions, zero_division=0
    )

    recall = recall_score(
        y_test, predictions, zero_division=0
    )

    f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    tn, fp, fn, tp = confusion_matrix(
        y_test, predictions, labels=[0, 1]
    ).ravel()

    results.append({
        "Threshold": threshold,
        "Precision": precision,
        "Recall": recall,
        "F1-score": f1,
        "True Positives": tp,
        "False Positives": fp,
        "False Negatives": fn,
        "True Negatives": tn
    })

# ==========================================
# 4. DISPLAY RESULTS
# ==========================================

results_df = pd.DataFrame(results)

print("\n===================================")
print("THRESHOLD PERFORMANCE")
print("===================================")

print(results_df.to_string(index=False))

# ==========================================
# 5. IDENTIFY BEST F1 THRESHOLD
# ==========================================

best_index = results_df["F1-score"].idxmax()

best_result = results_df.loc[best_index]

print("\n===================================")
print("BEST THRESHOLD BY F1-SCORE")
print("===================================")

print(best_result)

# ==========================================
# 6. VISUALIZE METRICS
# ==========================================

plt.figure(figsize=(10, 6))

plt.plot(
    results_df["Threshold"],
    results_df["Precision"],
    marker="o",
    label="Precision"
)

plt.plot(
    results_df["Threshold"],
    results_df["Recall"],
    marker="o",
    label="Recall"
)

plt.plot(
    results_df["Threshold"],
    results_df["F1-score"],
    marker="o",
    label="F1-score"
)

plt.xlabel("Classification Threshold")
plt.ylabel("Performance Score")
plt.title("Random Forest Threshold Optimization")
plt.legend()
plt.grid()

visualization_path = os.path.join(
    base_path, "visualizations"
)

os.makedirs(visualization_path, exist_ok=True)

plt.savefig(
    os.path.join(
        visualization_path,
        "threshold_optimization.png"
    ),
    dpi=300
)

plt.show()

# ==========================================
# 7. SAVE RESULTS
# ==========================================

reports_path = os.path.join(
    base_path, "reports"
)

os.makedirs(reports_path, exist_ok=True)

results_df.to_csv(
    os.path.join(
        reports_path,
        "threshold_optimization_results.csv"
    ),
    index=False
)

print("\nThreshold results saved successfully.")
print("THRESHOLD OPTIMIZATION COMPLETED.")
