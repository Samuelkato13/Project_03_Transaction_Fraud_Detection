
# PROJECT 03: TRANSACTION FRAUD DETECTION
# SCRIPT 04: FEATURE ENGINEERING

import pandas as pd
import numpy as np

# 1. Load prepared dataset
df = pd.read_csv(
    "C:/Users/1/Desktop/DataScience_Portfolio/Project_03_Transaction_Fraud_Detection/data/transactions_prepared.csv"
)

print("\n========== ORIGINAL PREPARED DATA ==========")
print("Shape:", df.shape)

# 2. Sender balance change
df["sender_balance_change"] = (
    df["oldbalanceOrg"] - df["newbalanceOrig"]
)

# 3. Receiver balance change
df["receiver_balance_change"] = (
    df["newbalanceDest"] - df["oldbalanceDest"]
)

# 4. Sender balance error
df["sender_balance_error"] = (
    df["sender_balance_change"] - df["amount"]
)

# 5. Receiver balance error
df["receiver_balance_error"] = (
    df["receiver_balance_change"] - df["amount"]
)

# 6. Inspect engineered features
new_features = [
    "sender_balance_change",
    "receiver_balance_change",
    "sender_balance_error",
    "receiver_balance_error"
]

print("\n========== ENGINEERED FEATURE SUMMARY ==========")
print(df[new_features].describe())

# 7. Compare engineered features by fraud status
print("\n========== FEATURE COMPARISON BY FRAUD STATUS ==========")

print(
    df.groupby("isFraud")[new_features].mean()
)

# 8. Save engineered dataset
df.to_csv(
    "C:/Users/1/Desktop/DataScience_Portfolio/Project_03_Transaction_Fraud_Detection/data/transactions_engineered.csv",
    index=False
)

print("\n========== FEATURE ENGINEERING COMPLETED ==========")
print("Final dataset shape:", df.shape)
print("Saved: transactions_engineered.csv")
