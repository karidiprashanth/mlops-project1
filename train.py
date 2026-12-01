import argparse, json
import joblib, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
def train(data: str, trees: int, seed: int = 42) -> float:
    df = pd.read_csv(data)
    df.index = range(1, len(df) + 1)
    df.index.name = 'ID'
    df = df["tenure","Churn"]
    X, y = df.drop(columns=["Churn"]), df["Churn"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)
    model = RandomForestClassifier(n_estimators=trees, random_state=seed).fit(Xtr, ytr)
    joblib.dump(model, "model.joblib")
    return model.score(Xte, yte)
if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Train the churn model")
    p.add_argument("--data", required=True)
    p.add_argument("--trees", type=int, default=200)
    a = p.parse_args()
    with open("metrics.json", "w") as f:
        json.dump({"accuracy": train(a.data, a.trees)}, f)
 