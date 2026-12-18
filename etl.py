import logging
import pandas as pd
logging.basicConfig(level=logging.INFO)
log = logging.getLogger("etl")
 
def extract(path: str) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["Order Date"], dayfirst=True)
 
def transform(df: pd.DataFrame) -> pd.DataFrame:
    df = df.drop_duplicates("Order ID").dropna(subset=["Order ID"])
    return df
 
def load(df: pd.DataFrame, out: str) -> None:
    df.to_parquet(out, index=False)  # requires pyarrow
    log.info("wrote %d rows to %s", len(df), out)
if __name__ == "__main__":
    load(transform(extract("dataset/Orders.csv")), "dataset/processed/daily_spend.parquet")
