from pathlib import Path
 
import joblib
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
 
X, y = load_iris(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.3, random_state=42)
model = make_pipeline(StandardScaler(),
                      RandomForestClassifier(random_state=42,max_features="sqrt",max_depth=2,max_leaf_nodes=3))
model.fit(X_tr, y_tr)
print(f"accuracy: {model.score(X_te, y_te):.3f}")
Path("models").mkdir(exist_ok=True)
joblib.dump(model, "models/model.joblib")
