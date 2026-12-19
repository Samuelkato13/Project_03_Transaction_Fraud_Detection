
import os
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    average_precision_score,
    roc_auc_score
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

# ==========================================
# 2. CREATE TRAIN, VALIDATION AND TEST SETS
# ==========================================

X_temp, X_test, y_temp, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp,
    test_size=0.25,
    random_state=42,
    stratify=y_temp
)

print("TRAINING RECORDS:", len(X_train))
print("VALIDATION RECORDS:", len(X_val))
print("TEST RECORDS:", len(X_test))

print("\nFraud cases:")
print("Training:", y_train.sum())
print("Validation:", y_val.sum())
print("Testing:", y_test.sum())

# ==========================================
# 3. PREPROCESSING
# ==========================================

categorical_features = ["type"]

numerical_features = [
    col for col in X.columns
    if col not in categorical_features
]

preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ]),
            numerical_features
        ),
        (
            "cat",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore"))
            ]),
            categorical_features
        )
    ]
)

# ==========================================
# 4. TRAIN RANDOM FOREST
# ==========================================

model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ))
])

model.fit(X_train, y_train)

print("\nRandom Forest training completed.")

# ==========================================
# 5. SELECT THRESHOLD USING VALIDATION DATA
# ==========================================

val_probabilities = model.predict_proba(X_val)[:, 1]

thresholds = [
    0.05, 0.10, 0.15, 0.20, 0.25,
    0.30, 0.35, 0.40, 0.45, 0.50,
    0.55, 0.60, 0.65, 0.70, 0.75,
    0.80, 0.85, 0.90, 0.95
]

results = []

for threshold in thresholds:

    predictions = (
        val_probabilities >= threshold
    ).astype(int)

    precision = precision_score(
        y_val, predictions, zero_division=0
    )

    recall = recall_score(
        y_val, predictions, zero_division=0
    )

    f1 = f1_score(
        y_val, predictions, zero_division=0
    )

    tn, fp, fn, tp = confusion_matrix(
        y_val, predictions, labels=[0, 1]
    ).ravel()

    results.append({
        "Threshold": threshold,
        "Precision": precision,
        "Recall": recall,
        "F1-score": f1,
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn
    })

results_df = pd.DataFrame(results)

print("\nVALIDATION RESULTS")
print(results_df.to_string(index=False))

# Select threshold with highest validation F1
best_index = results_df["F1-score"].idxmax()
best_threshold = results_df.loc[best_index, "Threshold"]

print("\nSelected threshold:", best_threshold)

# ==========================================
# 6. FINAL EVALUATION ON UNTOUCHED TEST SET
# ==========================================

test_probabilities = model.predict_proba(X_test)[:, 1]

test_predictions = (
    test_probabilities >= best_threshold
).astype(int)

print("\nFINAL TEST RESULTS")
print("Selected threshold:", best_threshold)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, test_predictions))

print("\nClassification Report:")
print(classification_report(
    y_test,
    test_predictions,
    zero_division=0
))

print("\nPrecision:", precision_score(
    y_test, test_predictions, zero_division=0
))

print("Recall:", recall_score(
    y_test, test_predictions, zero_division=0
))

print("F1-score:", f1_score(
    y_test, test_predictions, zero_division=0
))

print("ROC-AUC:", roc_auc_score(
    y_test, test_probabilities
))

print("PR-AUC:", average_precision_score(
    y_test, test_probabilities
))

# ==========================================
# 7. SAVE RESULTS AND MODEL
# ==========================================

reports_path = os.path.join(base_path, "reports")
models_path = os.path.join(base_path, "models")

os.makedirs(reports_path, exist_ok=True)
os.makedirs(models_path, exist_ok=True)

results_df.to_csv(
    os.path.join(
        reports_path,
        "validation_threshold_results.csv"
    ),
    index=False
)

joblib.dump(
    model,
    os.path.join(
        models_path,
        "random_forest_validated.pkl"
    )
)

with open(
    os.path.join(
        reports_path,
        "selected_threshold.txt"
    ),
    "w"
) as file:
    file.write(str(best_threshold))

print("\nValidation results saved.")
print("Validated model saved.")
print("\nFINAL EVALUATION COMPLETED.")
