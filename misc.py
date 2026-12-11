from sklearn.datasets import load_breast_cancer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from scipy.stats import randint
from sklearn.model_selection import RandomizedSearchCV
from sklearn.model_selection import StratifiedKFold

 
X, y = load_breast_cancer(return_X_y=True)
models = {
    "baseline": DummyClassifier(strategy="most_frequent"),
    "logreg": make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=10000)),
    "forest": RandomForestClassifier(n_estimators=147,max_depth=20,min_samples_leaf=1,max_features="sqrt"),
}
for name, m in models.items():
    s = cross_val_score(m, X, y, cv=5, scoring="f1")
    print(f"{name:9s} F1 = {s.mean():.3f} +/- {s.std():.3f}")

 
param_dist = {
    "n_estimators": randint(100, 600),
    "max_depth": [None, 5, 10, 20, 30, 40],
    "min_samples_leaf": randint(1, 20),
    "max_features": ["sqrt", "log2", 0.5],
}
cv = StratifiedKFold(5, shuffle=True, random_state=42)
search = RandomizedSearchCV(
    RandomForestClassifier(random_state=42), param_dist,
    n_iter=40, cv=cv, scoring="roc_auc", n_jobs=-1,
    random_state=42)
search.fit(X, y)
print(search.best_params_, round(search.best_score_, 3))
