# Real-Time Transaction Fraud & Anomaly Detection

## Project Overview

This project explores the use of machine learning to identify potentially fraudulent financial transactions using transaction-level data.

The objective is to develop a fraud detection workflow that analyses transaction behaviour, identifies suspicious patterns, evaluates classification models, and determines an appropriate decision threshold for detecting fraudulent transactions.

The project uses a 150,000-record sample of the PaySim synthetic financial transaction dataset.

**Project focus:** Post-transaction fraud monitoring and anomaly detection.

## Objectives

- Explore transaction data and identify patterns associated with fraudulent activities.
- Analyse fraud distribution across transaction types and transaction time steps.
- Engineer financial balance-related features.
- Train and compare machine learning classification models.
- Evaluate model performance under severe class imbalance.
- Optimize the classification threshold using validation data.
- Identify the features that contribute most to the final model's predictions.

## Dataset

The project uses a 150,000-record PaySim sample.

The original dataset contains transaction information such as:

- Transaction amount
- Transaction type
- Sender's previous and new balances
- Receiver's previous and new balances
- Transaction time step
- Fraud classification label

### Dataset characteristics

| Characteristic | Result |
|---|---:|
| Records | 150,000 |
| Original columns | 11 |
| Fraudulent transactions | 129 |
| Legitimate transactions | 149,871 |
| Fraud percentage | 0.086% |
| Missing values | 0 |
| Duplicate records | 0 |
| Transaction steps covered | 1–12 |

The dataset is highly imbalanced, with fraudulent transactions representing a very small proportion of the observations.

## Methodology

### 1. Data Exploration and Analysis

The dataset was examined to understand its structure, distributions, data quality, and fraud patterns.

The analysis investigated:
- Fraud distribution.
- Fraud rates across transaction types.
- Transaction amounts for legitimate and fraudulent transactions.
- Fraud activity across simulation time steps.
- Differences in sender and receiver account balances.

### 2. Data Preprocessing

The preprocessing stage involved:
- Checking for missing values and duplicates.
- Removing transaction identifiers.
- Removing the `isFlaggedFraud` column because it contained only zero values.
- Separating the input features from the fraud classification target.

### 3. Feature Engineering

Four additional financial features were created:

| Feature | Calculation |
|---|---|
| sender_balance_change | oldbalanceOrg - newbalanceOrig |
| receiver_balance_change | newbalanceDest - oldbalanceDest |
| sender_balance_error | sender_balance_change - amount |
| receiver_balance_error | receiver_balance_change - amount |

These features capture changes and inconsistencies in account balances associated with each transaction.

### 4. Model Training

Two classification algorithms were trained:

- Logistic Regression
- Random Forest Classifier

The preprocessing pipeline included:
- Median imputation and standardization for numerical features.
- Most-frequent imputation and one-hot encoding for categorical features.
- Class weighting to account for the imbalance between legitimate and fraudulent transactions.

### 5. Model Evaluation

The models were evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Precision-Recall AUC
- Confusion matrices

Because fraud detection involves highly imbalanced data, particular attention was given to precision, recall, and the number of false positives.

### 6. Threshold Optimization and Validation

A separate validation workflow was established using a stratified 60/20/20 training, validation, and testing split.

The classification threshold was selected using the validation dataset and then evaluated on an untouched test dataset.

The selected Random Forest threshold was **0.25**.

### 7. Feature Importance

Random Forest feature importance was used to identify which input variables contributed most to the model's predictions.

The five most important features were:

| Feature | Importance |
|---|---:|
| sender_balance_error | 0.249732 |
| sender_balance_change | 0.143125 |
| newbalanceOrig | 0.117148 |
| step | 0.102362 |
| type_PAYMENT | 0.083688 |

Sender balance-related features had the greatest importance in this model.

## Model Performance

### Logistic Regression

| Metric | Result |
|---|---:|
| Accuracy | 91.18% |
| Precision | 0.90% |
| Recall | 92.31% |
| F1-score | 0.0178 |
| ROC-AUC | 0.9648 |
| PR-AUC | 0.1538 |

### Random Forest — Initial Evaluation

| Metric | Result |
|---|---:|
| Accuracy | 99.99% |
| Precision | 100% |
| Recall | 88.46% |
| F1-score | 0.9388 |
| ROC-AUC | 0.9611 |
| PR-AUC | 0.9231 |

### Random Forest — Final Validated Evaluation

The final model was evaluated using the separately held-out test dataset and the threshold selected on validation data.

| Metric | Result |
|---|---:|
| Selected threshold | 0.25 |
| Accuracy | 99.99% |
| Precision | 96.00% |
| Recall | 92.31% |
| F1-score | 94.12% |
| ROC-AUC | 0.9610 |
| PR-AUC | 0.9231 |

**Final confusion matrix:**

| | Predicted Legitimate | Predicted Fraud |
|---|---:|---:|
| Actual Legitimate | 29,973 | 1 |
| Actual Fraud | 2 | 24 |

The final model detected 24 of the 26 fraudulent transactions in the test dataset, with one false positive.

## Key Findings

1. Fraudulent transactions in this sample were observed in the TRANSFER and CASH_OUT transaction categories.
2. TRANSFER had the highest observed fraud rate among the transaction types.
3. Sender balance-related features were particularly important to the Random Forest model.
4. Random Forest achieved a better balance between precision and recall than Logistic Regression in the evaluated results.
5. Selecting the classification threshold using validation data improved the model's ability to detect fraudulent transactions while controlling false alarms.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Joblib

## Project Structure

```text
Project_03_Transaction_Fraud_Detection/
│
├── data/
│   ├── PaySim_150000.csv
│   ├── transactions_prepared.csv
│   └── transactions_engineered.csv
│
├── analysis/
│   ├── 01_dataset_exploration.py
│   ├── 02_exploratory_data_analysis.py
│   ├── 03_data_preprocessing.py
│   ├── 04_feature_engineering.py
│   ├── 05_model_training.py
│   ├── 06_model_evaluation.py
│   ├── 07_model_visualization.py
│   ├── 08_threshold_optimization.py
│   ├── 09_validation_and_final_evaluation.py
│   └── 10_feature_importance.py
│
├── models/
│   └── random_forest_validated.pkl
│
├── visualizations/
│
├── reports/
│
├── README.md
└── requirements.txt
```

## Limitations and Future Improvements

- The analysis uses a 150,000-record sample rather than the complete PaySim dataset.
- The sample covers only simulation steps 1–12.
- Only 26 fraudulent transactions occur in the final test dataset, so performance estimates should be interpreted cautiously.
- The random stratified split does not fully represent a chronological deployment scenario. Future evaluation should include time-based validation.
- Some engineered features use post-transaction account balances. Therefore, this workflow is intended for post-transaction monitoring rather than pre-authorization fraud prevention.
- Future work could investigate streaming transaction data, model drift monitoring, and periodic model retraining.

## Conclusion

This project demonstrates an end-to-end machine learning workflow for financial transaction fraud detection, from data exploration and feature engineering to model validation, threshold optimization, and feature importance analysis.

The final validated Random Forest model achieved an F1-score of 94.12% and recall of 92.31% on the held-out test dataset.

The findings demonstrate how transaction behaviour and account balance patterns can support automated fraud monitoring in financial institutions.
