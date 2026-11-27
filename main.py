from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd
 
@dataclass
class Config:
    data_path: Path = Path("data/churn.csv")
    target: str = "churn"
    seed: int = 42
 
def load_xy(cfg: Config) -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(cfg.data_path)
    df["log_charges"] = np.log1p(df["total_charges"])
    return df.drop(columns=[cfg.target]), df[cfg.target]
 
rng = np.random.default_rng(Config().seed)
