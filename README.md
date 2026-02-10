Telco Customer Churn Prediction (Tabular ML)
Objective

The objective of this project is to predict whether a telecom customer will churn (Yes/No) using historical customer data.
This is a binary classification problem solved using classical machine learning techniques.

The project clearly separates:

Model training

Model evaluation

to ensure reproducibility and clarity, as required.

Dataset

Source: Kaggle – Telco Customer Churn Dataset

File: WA_Fn-UseC_-Telco-Customer-Churn.csv

Target variable: Churn

1 → Customer churned

0 → Customer did not churn

The dataset includes customer demographics, account information, and service usage details.

Repository Structure
Telco-Customer-Churn-ICSSR/
├── archive/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── train.py
├── evaluate.py
├── churn_model.pkl
├── scaler.pkl
├── results.xlsx
├── requirements.txt
└── README.md

Train–Test Split

Split ratio: 80% training, 20% testing

Method: train_test_split from scikit-learn

Stratification: Applied on the target variable (Churn)

Random state: 42

Data Preprocessing

The following preprocessing steps were applied in both training and evaluation:

Removed the customerID column

Converted TotalCharges to numeric format

Handled missing values using median imputation

Converted the target variable Churn to binary values

One-hot encoded categorical variables

Applied feature scaling using StandardScaler

Ensured no missing values before model training

Training Code (train.py)

Loads and preprocesses the dataset

Splits data into training and testing sets

Trains a Gradient Boosting Classifier

Saves the trained model (churn_model.pkl)

Saves the scaler (scaler.pkl)

Evaluation Code (evaluate.py)

Loads the trained model and scaler

Evaluates the model on the test set

Computes:

Accuracy

Precision

Recall

F1-score

Support

Stores evaluation results in results.xlsx

Models Used

Logistic Regression (baseline)

Random Forest Classifier

Gradient Boosting Classifier (best model)

Evaluation Metrics

The following metrics were used:

Accuracy

Precision

Recall

F1-Score

Support

A detailed classification report was generated for the test dataset.

Best Result

Best Model: Gradient Boosting Classifier
Final Accuracy: ~80.2%

              precision    recall  f1-score   support
           0       0.84      0.91      0.87      1035
           1       0.66      0.52      0.58       374

    accuracy                           0.80      1409
   macro avg       0.75      0.71      0.73      1409
weighted avg       0.79      0.80      0.79      1409

Results Storage

Final evaluation metrics are stored in results.xlsx

This allows easy reporting and verification of results

How to Run
python train.py
python evaluate.py

Conclusion

This project presents a clean, reproducible machine learning solution for customer churn prediction using tabular data.
An accuracy of approximately 80% aligns with standard benchmarks for this dataset and reflects a realistic, well-generalized model.

Author

Sameeksha Deepak Khurpe