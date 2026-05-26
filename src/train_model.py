# src/train_model.py

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
import joblib

from data_preprocessing import load_data

X_train, X_test, y_train, y_test = load_data()

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)

print(f"MAE: {mae}")

joblib.dump(model, "models/model.pkl")

print("Model Saved Successfully!")