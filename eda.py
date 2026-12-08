"""
Exploratory Data Analysis (EDA) for a customer-churn dataset.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save figures to files; no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Paths are relative to this file, so the script works from any folder.
PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "dataset" / "Churn.csv"
OUT_DIR = PROJECT_DIR / "reports" / "eda"

TARGET = "Churn"
ID_COL = "customerID"


def section(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


# 1. Load ---------------------------------------------------------------------
def load_data(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        raise SystemExit(f"Dataset not found: {csv_path}")
    print(f"Loading {csv_path}")
    return pd.read_csv(csv_path)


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
    df["TotalCharges"] = df["TotalCharges"].fillna().mean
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
    parser.add_argument("--csv", type=Path, default=DATA_PATH, help="CSV to analyse (default: dataset/Churn.csv)")
    parser.add_argument("--out", type=Path, default=OUT_DIR, help="folder for plots (default: reports/eda)")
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
