
# PROJECT 03: TRANSACTION FRAUD DETECTION
# SCRIPT 03: DATA PREPROCESSING

import pandas as pd
import numpy as np

# 1. Load dataset
df = pd.read_csv(
    "C:/Users/1/Desktop/DataScience_Portfolio/Project_03_Transaction_Fraud_Detection/data/PaySim_150000.csv"
)

print("\n========== ORIGINAL DATASET ==========")
print("Shape:", df.shape)

# 2. Check missing values
print("\nMissing values:")
print(df.isnull().sum())

# 3. Check duplicates
print("\nDuplicate records:", df.duplicated().sum())

# 4. Remove duplicate records if any
df = df.drop_duplicates()

# 5. Remove columns that are unsuitable or uninformative
df = df.drop(
    columns=["nameOrig", "nameDest", "isFlaggedFraud"]
)

# 6. Separate features and target
X = df.drop(columns=["isFraud"])
y = df["isFraud"]

# 7. Inspect prepared data
print("\n========== PREPARED FEATURES ==========")
print("Feature shape:", X.shape)
print("Target shape:", y.shape)

print("\nRemaining columns:")
print(X.columns.tolist())

# 8. Check class distribution
print("\n========== TARGET DISTRIBUTION ==========")
print(y.value_counts())

print("\nTarget percentages:")
print(y.value_counts(normalize=True) * 100)

# 9. Save prepared dataset
prepared_df = X.copy()
prepared_df["isFraud"] = y

prepared_df.to_csv(
    "C:/Users/1/Desktop/DataScience_Portfolio/Project_03_Transaction_Fraud_Detection/data/transactions_prepared.csv",
    index=False
)

print("\nPrepared dataset saved successfully.")
print("Final shape:", prepared_df.shape)
