import pandas as pd
import numpy as np

# 1. Load the dataset
# 1. Load the dataset
df = pd.read_csv(
    "C:/Users/1/Desktop/DataScience_Portfolio/Project_03_Transaction_Fraud_Detection/data/PaySim_150000.csv"
)
# 2. Display basic dataset information
print("\n========== DATASET OVERVIEW ==========")

print("Dataset shape:", df.shape)

print("\nFirst 5 records:")
print(df.head())

# 3. Inspect column names and data types
print("\n========== DATASET INFORMATION ==========")
df.info()

# 4. Check missing values
print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

# 5. Check duplicate records
print("\n========== DUPLICATE RECORDS ==========")
print("Number of duplicates:", df.duplicated().sum())

# 6. Statistical summary
print("\n========== STATISTICAL SUMMARY ==========")
print(df.describe())

# 7. Examine transaction types
print("\n========== TRANSACTION TYPES ==========")
print(df["type"].value_counts())

# 8. Examine fraud distribution
print("\n========== FRAUD DISTRIBUTION ==========")
print(df["isFraud"].value_counts())

print("\nFraud percentages:")
print(df["isFraud"].value_counts(normalize=True) * 100)

# 9. Examine flagged transactions
print("\n========== FLAGGED TRANSACTIONS ==========")
print(df["isFlaggedFraud"].value_counts())

print("\n========== EXPLORATION COMPLETED ==========")
