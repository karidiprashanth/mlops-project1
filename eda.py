"""
Exploratory Data Analysis (EDA) for a customer-churn dataset.
"""

import argparse
import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save figures to files; no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Sample dataset: 30 telecom customers (same columns as dataset/Churn.csv).
# It has deliberate data-quality issues to find during EDA:
#   - TotalCharges is text, with blank values for brand-new customers
#   - customer 0007-AAAA appears twice (a duplicate row)
#   - one MonthlyCharges value (999.0) is an obvious outlier
# ---------------------------------------------------------------------------
SAMPLE_CSV = """customerID,gender,SeniorCitizen,Partner,tenure,Contract,InternetService,PaymentMethod,MonthlyCharges,TotalCharges,Churn
0001-AAAA,Female,0,Yes,1,Month-to-month,DSL,Electronic check,29.85,29.85,No
0002-AAAA,Male,0,No,34,One year,DSL,Mailed check,56.95,1889.5,No
0003-AAAA,Male,0,No,2,Month-to-month,DSL,Mailed check,53.85,108.15,Yes
0004-AAAA,Male,0,No,45,One year,DSL,Bank transfer,42.30,1840.75,No
0005-AAAA,Female,0,No,2,Month-to-month,Fiber optic,Electronic check,70.70,151.65,Yes
0006-AAAA,Female,0,No,8,Month-to-month,Fiber optic,Electronic check,99.65,820.5,Yes
0007-AAAA,Male,0,No,22,Month-to-month,Fiber optic,Credit card,89.10,1949.4,No
0007-AAAA,Male,0,No,22,Month-to-month,Fiber optic,Credit card,89.10,1949.4,No
0008-AAAA,Female,0,No,10,Month-to-month,DSL,Mailed check,29.75,301.9,No
0009-AAAA,Female,0,Yes,28,Month-to-month,Fiber optic,Electronic check,104.80,3046.05,Yes
0010-AAAA,Male,0,No,62,One year,DSL,Bank transfer,56.15,3487.95,No
0011-AAAA,Male,0,Yes,13,Month-to-month,DSL,Mailed check,49.95,587.45,No
0012-AAAA,Male,0,No,16,Two year,No,Credit card,18.95,326.8,No
0013-AAAA,Male,0,Yes,58,One year,Fiber optic,Credit card,100.35,5681.1,No
0014-AAAA,Male,0,No,49,Month-to-month,Fiber optic,Bank transfer,103.70,5036.3,Yes
0015-AAAA,Male,0,No,25,Month-to-month,Fiber optic,Electronic check,105.50,2686.05,No
0016-AAAA,Female,0,Yes,69,Two year,Fiber optic,Credit card,113.25,7895.15,No
0017-AAAA,Female,0,No,52,One year,No,Mailed check,20.65,1022.95,No
0018-AAAA,Male,0,No,71,Two year,Fiber optic,Bank transfer,106.70,7382.25,No
0019-AAAA,Female,1,Yes,10,Month-to-month,DSL,Credit card,55.20,528.35,Yes
0020-AAAA,Female,1,No,21,Month-to-month,Fiber optic,Electronic check,90.05,1862.9,No
0021-AAAA,Male,1,No,1,Month-to-month,Fiber optic,Electronic check,39.65,39.65,Yes
0022-AAAA,Male,0,Yes,12,One year,No,Bank transfer,19.80,202.25,No
0023-AAAA,Male,0,No,1,Month-to-month,No,Mailed check,20.15,20.15,Yes
0024-AAAA,Male,0,Yes,58,Two year,DSL,Credit card,59.90,3505.1,No
0025-AAAA,Male,0,Yes,0,Two year,DSL,Bank transfer,52.55, ,No
0026-AAAA,Female,0,Yes,0,Two year,No,Mailed check,20.25, ,No
0027-AAAA,Female,1,No,5,Month-to-month,Fiber optic,Electronic check,999.00,4995.0,Yes
0028-AAAA,Male,0,Yes,72,Two year,Fiber optic,Credit card,109.70,7904.25,No
0029-AAAA,Female,0,No,3,Month-to-month,Fiber optic,Electronic check,84.60,235.65,Yes
0030-AAAA,Male,1,Yes,40,One year,Fiber optic,Bank transfer,95.10,3792.4,No
"""

TARGET = "Churn"
ID_COL = "customerID"


def section(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


# 1. Load ---------------------------------------------------------------------
def load_data(csv_path: str | None) -> pd.DataFrame:
    if csv_path:
        print(f"Loading {csv_path}")
        return pd.read_csv(csv_path)
    print("Loading embedded sample dataset (30 rows)")
    return pd.read_csv(io.StringIO(SAMPLE_CSV))


# 2. Overview -----------------------------------------------------------------
def overview(df: pd.DataFrame) -> None:
    section("1. OVERVIEW")
    print(f"Rows: {df.shape[0]}  Columns: {df.shape[1]}")
    print("\nColumn types:")
    print(df.dtypes.to_string())
    print("\nFirst 5 rows:")
    print(df.head().to_string())


# 3. Data quality -------------------------------------------------------------
def data_quality(df: pd.DataFrame) -> None:
    section("2. DATA QUALITY")
    # Blank strings (" ") are a hidden form of missing data, so count them too.
    blanks = df.apply(lambda c: c.astype(str).str.strip().eq("").sum())
    report = pd.DataFrame({"missing (NaN)": df.isna().sum(), "blank strings": blanks})
    report = report[(report.T != 0).any()]
    print("Missing / blank values:")
    print(report.to_string() if not report.empty else "  none")

    print(f"\nFully duplicated rows: {df.duplicated().sum()}")
    if ID_COL in df:
        print(f"Duplicated {ID_COL}s: {df[ID_COL].duplicated().sum()}")

    print("\nUnique values per column:")
    print(df.nunique().to_string())


# 4. Cleaning -----------------------------------------------------------------
def clean(df: pd.DataFrame) -> pd.DataFrame:
    section("3. CLEANING")
    df = df.copy()

    before = len(df)
    df = df.drop_duplicates()
    print(f"Dropped {before - len(df)} duplicate row(s)")

    # TotalCharges arrives as text because of blank values; convert to numbers.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    n_missing = df["TotalCharges"].isna().sum()
    # Customers with tenure 0 have not been billed yet, so 0 is the right fill.
    df["TotalCharges"] = df["TotalCharges"].fillna(0.0)
    print(f"Converted TotalCharges to numeric; filled {n_missing} blank(s) with 0")

    # SeniorCitizen is 0/1 but means Yes/No: treat it as a category.
    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})

    # Numeric target (1 = churned) makes rates easy: the mean is the churn rate.
    df["churn_flag"] = (df[TARGET] == "Yes").astype(int)
    print("Added churn_flag (1 = churned)")
    return df


def column_groups(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    skip = {ID_COL, TARGET, "churn_flag"}
    numeric = [c for c in df.select_dtypes(include="number").columns if c not in skip]
    categorical = [c for c in df.columns if c not in numeric and c not in skip]
    return numeric, categorical


# 5. Univariate ---------------------------------------------------------------
def univariate(df: pd.DataFrame, numeric: list[str], categorical: list[str], out: Path) -> None:
    section("4. UNIVARIATE ANALYSIS")
    stats = df[numeric].describe().T
    stats["skew"] = df[numeric].skew()
    print("Numeric summary:")
    print(stats.round(2).to_string())

    print("\nCategory counts:")
    for col in categorical:
        counts = df[col].value_counts()
        print(f"\n{col}:")
        print(counts.to_string())

    fig, axes = plt.subplots(1, len(numeric), figsize=(5 * len(numeric), 4))
    for ax, col in zip(np.atleast_1d(axes), numeric):
        ax.hist(df[col], bins=15, color="#12A39A", edgecolor="white")
        ax.set_title(f"Distribution of {col}")
        ax.set_xlabel(col)
        ax.set_ylabel("Customers")
    fig.tight_layout()
    save(fig, out / "01_numeric_distributions.png")


# 6. Target balance -----------------------------------------------------------
def target_balance(df: pd.DataFrame, out: Path) -> None:
    section("5. TARGET BALANCE")
    counts = df[TARGET].value_counts()
    share = df[TARGET].value_counts(normalize=True).mul(100).round(1)
    print(pd.DataFrame({"customers": counts, "percent": share}).to_string())
    print(f"\nOverall churn rate: {df['churn_flag'].mean():.1%}")

    fig, ax = plt.subplots(figsize=(5, 4))
    counts.plot.bar(ax=ax, color=["#1F6FD1", "#E0524E"], rot=0)
    ax.set_title("Churned vs retained customers")
    ax.set_ylabel("Customers")
    save(fig, out / "02_target_balance.png")


# 7. Bivariate ----------------------------------------------------------------
def bivariate(df: pd.DataFrame, numeric: list[str], categorical: list[str], out: Path) -> None:
    section("6. FEATURE vs CHURN")
    print("Churn rate by category (sorted high to low):")
    for col in categorical:
        rate = df.groupby(col)["churn_flag"].agg(["mean", "count"])
        rate = rate.rename(columns={"mean": "churn_rate"}).sort_values("churn_rate", ascending=False)
        rate["churn_rate"] = (rate["churn_rate"] * 100).round(1).astype(str) + "%"
        print(f"\n{col}:")
        print(rate.to_string())

    print("\nNumeric means for churned vs retained:")
    print(df.groupby(TARGET)[numeric].mean().round(2).to_string())

    # Churn rate by contract type: usually the strongest single signal.
    if "Contract" in df:
        rate = df.groupby("Contract")["churn_flag"].mean().sort_values()
        fig, ax = plt.subplots(figsize=(6, 4))
        rate.plot.barh(ax=ax, color="#F29E38")
        ax.set_xlabel("Churn rate")
        ax.set_title("Churn rate by contract type")
        save(fig, out / "03_churn_by_contract.png")

    # Box plots: how each numeric feature differs between churned and retained.
    fig, axes = plt.subplots(1, len(numeric), figsize=(5 * len(numeric), 4))
    for ax, col in zip(np.atleast_1d(axes), numeric):
        groups = [df.loc[df[TARGET] == v, col] for v in ("No", "Yes")]
        ax.boxplot(groups, tick_labels=["Retained", "Churned"])
        ax.set_title(col)
    fig.suptitle("Numeric features by churn")
    fig.tight_layout()
    save(fig, out / "04_numeric_by_churn.png")


# 8. Correlation --------------------------------------------------------------
def correlation(df: pd.DataFrame, numeric: list[str], out: Path) -> None:
    section("7. CORRELATION")
    corr = df[numeric + ["churn_flag"]].corr()
    print(corr.round(2).to_string())

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(corr)), corr.columns)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=9)
    fig.colorbar(im, ax=ax)
    ax.set_title("Correlation matrix")
    fig.tight_layout()
    save(fig, out / "05_correlation.png")


# 9. Outliers -----------------------------------------------------------------
def outliers(df: pd.DataFrame, numeric: list[str]) -> None:
    section("8. OUTLIERS (IQR rule)")
    for col in numeric:
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        mask = (df[col] < low) | (df[col] > high)
        print(f"{col}: valid range [{low:.2f}, {high:.2f}] -> {mask.sum()} outlier(s)")
        if mask.any():
            cols = [c for c in (ID_COL, col) if c in df]
            print(df.loc[mask, cols].to_string(index=False))


def save(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  [saved plot] {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="EDA for a customer-churn dataset")
    parser.add_argument("--csv", help="CSV to analyse (default: embedded sample)")
    parser.add_argument("--out", default="reports/eda", help="folder for plots")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    raw = load_data(args.csv)
    overview(raw)
    data_quality(raw)
    df = clean(raw)
    numeric, categorical = column_groups(df)
    univariate(df, numeric, categorical, out)
    target_balance(df, out)
    bivariate(df, numeric, categorical, out)
    correlation(df, numeric, out)
    outliers(df, numeric)

    section("DONE")
    print(f"Clean data: {df.shape[0]} rows. Plots saved in {out}/")


if __name__ == "__main__":
    main()
