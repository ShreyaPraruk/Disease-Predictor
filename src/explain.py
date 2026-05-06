import pandas as pd
import shap
import joblib
import matplotlib.pyplot as plt

# Load model
model = joblib.load("models/diabetes_model.pkl")

# Load dataset
df = pd.read_csv("data/diabetes.csv")

# Features
X = df.drop("Outcome", axis=1)

# Create explainer
explainer = shap.Explainer(model, X)

# SHAP values
shap_values = explainer(X)

# Plot
shap.plots.beeswarm(shap_values)

plt.show()