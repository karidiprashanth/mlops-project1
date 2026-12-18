import os
from pathlib import Path

import joblib
import numpy as np
from flask import Flask, jsonify, request

app = Flask(__name__)

# The model path can be overridden with an environment variable, e.g.
#   docker run -e MODEL_PATH=/models/v2.joblib -v $PWD/models:/models ...
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "model.joblib"
MODEL_PATH = Path(os.environ.get("MODEL_PATH", DEFAULT_MODEL_PATH))
model = joblib.load(MODEL_PATH)  # load once, at startup


@app.get("/health")
def health():
    return jsonify(status="ok")


@app.post("/predict")
def predict():
    data = request.get_json(silent=True)
    if not isinstance(data, dict) or "features" not in data:
        return jsonify(error='invalid input: expected JSON like {"features": [[...], ...]}'), 400

    n = model.n_features_in_
    try:
        X = np.asarray(data["features"], dtype=float)
    except (TypeError, ValueError) as exc:
        return jsonify(error=f"invalid input: {exc}"), 400

    if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] != n:
        return jsonify(error=f"invalid input: expected a non-empty list of rows with {n} numbers each"), 400
    if not np.isfinite(X).all():
        return jsonify(error="invalid input: values must be finite numbers"), 400

    return jsonify(predictions=model.predict(X).tolist())


if __name__ == "__main__":
    # Development server only. In Docker the app runs under gunicorn (see serve.py).
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5001)), debug=True)
