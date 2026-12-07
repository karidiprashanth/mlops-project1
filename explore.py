import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
 
df = pd.read_csv("dataset/Churn.csv")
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
fig.savefig("reports/churn_by_contract.png", dpi=120)
