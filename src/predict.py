import pandas as pd
import joblib

# Load model
model = joblib.load("models/model.pkl")

# Load dataset
df = pd.read_csv("data/housing.csv")

# Remove target column
X = df.drop("median_house_value", axis=1)

# Convert categorical columns
X = pd.get_dummies(X)

# Take first row
sample = X.iloc[[0]]

# Predict
prediction = model.predict(sample)

print("Predicted House Price:", prediction[0])