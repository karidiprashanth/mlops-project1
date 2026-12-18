from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd
 
@dataclass
class Config:
    data_path: Path = Path("dataset/Churn.csv")
    target: str = "Churn"
    seed: int = 42
 
def load_xy(cfg: Config) -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(cfg.data_path)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")  # blanks -> NaN
    df["log_charges"] = np.log1p(df["TotalCharges"])
    return df.drop(columns=[cfg.target]), df[cfg.target]
 
rng = np.random.default_rng(Config().seed)

if __name__ == "__main__":
    X, y = load_xy(Config())
    print(X.shape, y.value_counts().to_dict())
