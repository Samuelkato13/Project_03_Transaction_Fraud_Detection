
# PROJECT 03: TRANSACTION FRAUD DETECTION
# SCRIPT 02: EXPLORATORY DATA ANALYSIS

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# 1. Load dataset
df = pd.read_csv(
    "C:/Users/1/Desktop/DataScience_Portfolio/Project_03_Transaction_Fraud_Detection/data/PaySim_150000.csv"
)

# Create visualization folder if it does not exist
import os
os.makedirs("../visualizations", exist_ok=True)

# 2. Fraud by transaction type
fraud_by_type = df.groupby("type")["isFraud"].agg(
    ["count", "sum", "mean"]
)

fraud_by_type.columns = [
    "total_transactions", "fraud_transactions", "fraud_rate"
]

fraud_by_type["fraud_rate"] *= 100

print("\n========== FRAUD BY TRANSACTION TYPE ==========")
print(fraud_by_type.sort_values("fraud_rate", ascending=False))

# 3. Transaction amount comparison
print("\n========== TRANSACTION AMOUNT BY FRAUD STATUS ==========")
print(df.groupby("isFraud")["amount"].describe())

# 4. Fraud activity over time
fraud_over_time = df.groupby("step")["isFraud"].agg(
    ["count", "sum"]
)

print("\n========== FRAUD ACTIVITY BY TIME ==========")
print(fraud_over_time)

# 5. Visualize transaction types
plt.figure(figsize=(9, 5))
df["type"].value_counts().plot(kind="bar")

plt.title("Transaction Distribution by Type")
plt.xlabel("Transaction Type")
plt.ylabel("Number of Transactions")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("../visualizations/01_transaction_types.png")
plt.show()

# 6. Visualize fraud by transaction type
plt.figure(figsize=(9, 5))
fraud_by_type["fraud_transactions"].plot(kind="bar")

plt.title("Fraudulent Transactions by Transaction Type")
plt.xlabel("Transaction Type")
plt.ylabel("Number of Fraudulent Transactions")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("../visualizations/02_fraud_by_type.png")
plt.show()

# 7. Compare transaction amounts
plt.figure(figsize=(9, 5))

for fraud_status, label in [(0, "Legitimate"), (1, "Fraudulent")]:
    df.loc[df["isFraud"] == fraud_status, "amount"].plot(
        kind="hist",
        bins=40,
        alpha=0.6,
        label=label
    )

plt.title("Transaction Amount Distribution by Fraud Status")
plt.xlabel("Transaction Amount")
plt.ylabel("Frequency")
plt.legend()
plt.tight_layout()
plt.savefig("../visualizations/03_transaction_amounts.png")
plt.show()

# 8. Visualize fraud activity over time
plt.figure(figsize=(9, 5))
fraud_over_time["sum"].plot(kind="line", marker="o")

plt.title("Fraudulent Transactions Over Time")
plt.xlabel("Time Step (Hours)")
plt.ylabel("Number of Fraudulent Transactions")
plt.grid(True)
plt.tight_layout()
plt.savefig("../visualizations/04_fraud_over_time.png")
plt.show()

print("\n========== EDA COMPLETED ==========")



# 9. Calculate fraud rate by time step
fraud_over_time["fraud_rate"] = (
    fraud_over_time["sum"] / fraud_over_time["count"]
) * 100

print("\n========== FRAUD RATE BY TIME STEP ==========")
print(fraud_over_time)

# 10. Investigate sender balance changes
df["sender_balance_change"] = (
    df["oldbalanceOrg"] - df["newbalanceOrig"]
)

# 11. Investigate receiver balance changes
df["receiver_balance_change"] = (
    df["newbalanceDest"] - df["oldbalanceDest"]
)

print("\n========== BALANCE CHANGE BY FRAUD STATUS ==========")

print(
    df.groupby("isFraud")[
        ["sender_balance_change", "receiver_balance_change"]
    ].mean()
)

# 12. Compare transaction amounts by fraud status
print("\n========== MEDIAN TRANSACTION AMOUNT ==========")

print(df.groupby("isFraud")["amount"].median())
