from pathlib import Path

import joblib
import numpy as np
from flask import Flask, jsonify, request
 
app = Flask(__name__)
MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "model.joblib"
model = joblib.load(MODEL_PATH)  # load once, at startup
@app.get("/health")
def health():
    return jsonify(status="ok")
 
@app.post("/predict")
def predict():
    data = request.get_json(silent=True) or {}
    try:
        X = np.array(data["features"], dtype=float).reshape(-1, model.n_features_in_)
    except (KeyError, TypeError, ValueError) as exc:
        return jsonify(error=f"invalid input: {exc}"), 400
    return jsonify(predictions=model.predict(X).tolist())
 
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, debug=True)
