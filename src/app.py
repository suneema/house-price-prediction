# src/app.py

from flask import Flask, request, jsonify
import pandas as pd
import joblib

app = Flask(__name__)

model = joblib.load("models/model.pkl")

@app.route("/")
def home():
    return jsonify({
        "message": "House Price Prediction API Running"
    })

@app.route("/predict", methods=["POST"])
def predict():

    data = request.json

    df = pd.DataFrame([data])

    df = pd.get_dummies(df)

    prediction = model.predict(df)

    return jsonify({
        "predicted_price": float(prediction[0])
    })

if __name__ == "__main__":
    app.run(debug=True)