from sklearn.datasets import load_breast_cancer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
 
X, y = load_breast_cancer(return_X_y=True)
models = {
    "baseline": DummyClassifier(strategy="most_frequent"),
    "logreg": make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=10000)),
    "forest": RandomForestClassifier(random_state=42,n_estimators=9),
}
for name, m in models.items():
    s = cross_val_score(m, X, y, cv=5, scoring="f1")
    print(f"{name:9s} F1 = {s.mean():.3f} +/- {s.std():.3f}")
