from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
 
df = pd.read_csv("dataset/Churn.csv")
df["Churn"] = (df["Churn"] == "Yes").astype(int)  # Yes/No -> 1/0
print(df.shape)
print(df.dtypes.value_counts())
 
# NumPy: z-score a column without a loop
mc = df["MonthlyCharges"].to_numpy()
df["mc_z"] = (mc - mc.mean()) / mc.std()
 
# Pandas + Matplotlib: churn rate by contract
rate = df.groupby("Contract")["Churn"].mean()
fig, ax = plt.subplots(figsize=(6, 4))
rate.sort_values().plot.barh(ax=ax)
ax.set_xlabel("Churn rate")
Path("reports").mkdir(exist_ok=True)
fig.savefig("reports/churn_by_contract.png", dpi=120)
