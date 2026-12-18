import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

df = pd.read_csv("dataset/Churn.csv")
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")  # blanks -> NaN, imputed below
X, y = df.drop(columns=["customerID", "Churn"]), (df["Churn"] == "Yes").astype(int)
num = ["tenure", "MonthlyCharges", "TotalCharges"]
cat = ["Contract", "PaymentMethod", "InternetService"]
num_pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
cat_pipe = make_pipeline(SimpleImputer(strategy="most_frequent"),
                         OneHotEncoder(handle_unknown="ignore"))
pre = ColumnTransformer([("num", num_pipe, num), ("cat", cat_pipe, cat)])  # rest dropped
clf = Pipeline([("pre", pre), ("model", LogisticRegression(max_iter=1000))])
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
print(clf.fit(X_tr, y_tr).score(X_te, y_te))   # statistics learned from X_tr only
