import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from xgboost import XGBClassifier

# Load dataset
df = pd.read_csv("data/diabetes.csv")

# Inputs and output
X = df.drop("Outcome", axis=1)
y = df["Outcome"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Scaling
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Models
lr_model = LogisticRegression()
rf_model = RandomForestClassifier()
xgb_model = XGBClassifier()

# Train models
lr_model.fit(X_train, y_train)
rf_model.fit(X_train, y_train)
xgb_model.fit(X_train, y_train)

# Predictions
lr_pred = lr_model.predict(X_test)
rf_pred = rf_model.predict(X_test)
xgb_pred = xgb_model.predict(X_test)

# Accuracy
lr_accuracy = accuracy_score(y_test, lr_pred)
rf_accuracy = accuracy_score(y_test, rf_pred)
xgb_accuracy = accuracy_score(y_test, xgb_pred)

# F1 Scores
lr_f1 = f1_score(y_test, lr_pred)
rf_f1 = f1_score(y_test, rf_pred)
xgb_f1 = f1_score(y_test, xgb_pred)

# ROC AUC Scores
lr_auc = roc_auc_score(y_test, lr_pred)
rf_auc = roc_auc_score(y_test, rf_pred)
xgb_auc = roc_auc_score(y_test, xgb_pred)

# Results
print("\nLogistic Regression")
print("Accuracy:", lr_accuracy)
print("F1 Score:", lr_f1)
print("ROC AUC:", lr_auc)

print("\nRandom Forest")
print("Accuracy:", rf_accuracy)
print("F1 Score:", rf_f1)
print("ROC AUC:", rf_auc)

print("\nXGBoost")
print("Accuracy:", xgb_accuracy)
print("F1 Score:", xgb_f1)
print("ROC AUC:", xgb_auc)

# Select best model
best_model = lr_model

# Save best model
joblib.dump(best_model, "models/diabetes_model.pkl")
joblib.dump(scaler, "models/scaler.pkl")

print("\nBest Model Saved")