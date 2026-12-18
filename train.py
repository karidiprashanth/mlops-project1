"""Train the Iris classifier and save it for the API.

    python train.py

Writes models/model.joblib (loaded by app/app.py) and metrics.json.
"""

import json
from pathlib import Path

import joblib
import sklearn
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "models" / "model.joblib"
METRICS_PATH = PROJECT_DIR / "metrics.json"

X, y = load_iris(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=42)
model = make_pipeline(
    StandardScaler(),
    RandomForestClassifier(random_state=42, max_features="sqrt", max_depth=2, max_leaf_nodes=3),
)
model.fit(X_tr, y_tr)
accuracy = model.score(X_te, y_te)
print(f"accuracy: {accuracy:.3f}")

MODEL_PATH.parent.mkdir(exist_ok=True)
joblib.dump(model, MODEL_PATH)
METRICS_PATH.write_text(
    json.dumps({"accuracy": round(accuracy, 4), "sklearn_version": sklearn.__version__}, indent=2) + "\n"
)
print(f"saved {MODEL_PATH.relative_to(PROJECT_DIR)} and {METRICS_PATH.name}")
