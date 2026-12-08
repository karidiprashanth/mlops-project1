import time

import numpy as np
import pandas as pd

# Download latest version
# import kagglehub
# path = kagglehub.dataset_download("puneethra0/events-csv")
# print("Path to dataset files:", path)

CSV = "dataset/events.csv"
PARQUET = "dataset/events.parquet"
SLOW_LOOP_ROWS = 50_000  # the iterrows demo is O(minutes) on the full file

# user_id values are ~1.5e18, so they need int64; price fits in float32.
df = pd.read_csv(CSV,
                 usecols=["event_type", "price", "user_id"],
                 dtype={"event_type": "category",
                        "price": "float32",
                        "user_id": "int64"})
print(f"rows: {len(df):,}  memory: {df.memory_usage(deep=True).sum() / 1e6:.1f} MB")

# Slow: Python loop over rows (sampled, then extrapolated)
sample = df.head(SLOW_LOOP_ROWS)
t = time.perf_counter()
rev_loop = [r["price"] if r["event_type"] == "purchase" else 0.0
            for _, r in sample.iterrows()]
loop_s = time.perf_counter() - t
print(f"loop:       {loop_s:.3f}s for {len(sample):,} rows "
      f"(~{loop_s * len(df) / len(sample):.1f}s for all {len(df):,})")

# Fast: vectorised column maths, np.where instead of apply
t = time.perf_counter()
df["revenue"] = np.where(df["event_type"] == "purchase", df["price"], 0.0)
df["tier"] = np.where(df["revenue"] > 100, "high", "low")
print(f"vectorised: {time.perf_counter() - t:.3f}s for all {len(df):,} rows")

assert np.allclose(rev_loop, df["revenue"].head(SLOW_LOOP_ROWS)), "results differ"
print(f"total revenue: {df['revenue'].sum():,.2f}")

df.to_parquet(PARQUET)  # typed, compressed, fast to reload
print(f"wrote {PARQUET}")
