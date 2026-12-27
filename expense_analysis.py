"""
Expense Data Cleaning & Exploratory Data Analysis
Run: python expense_analysis.py
Dependencies: pandas, numpy, matplotlib
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent
INPUT_FILE = BASE_DIR / "expenses.csv"
CLEAN_FILE = BASE_DIR / "clean.csv"
SUMMARY_FILE = BASE_DIR / "category_totals.csv"
CHART_FILE = BASE_DIR / "category_expenses.png"

def clean_expenses(df: pd.DataFrame) -> pd.DataFrame:
    """Clean expense records with transparent, reproducible rules."""
    data = df.copy()
    data.columns = data.columns.str.strip().str.lower()

    # Standardize text fields
    for col in ["category", "description", "payment_method"]:
        data[col] = data[col].astype("string").str.strip()

    data["category"] = data["category"].str.title()
    data["payment_method"] = data["payment_method"].str.upper()
    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    data["amount"] = pd.to_numeric(data["amount"], errors="coerce")

    # Remove exact duplicate records
    data = data.drop_duplicates()

    # Fill missing category/payment method with explicit labels.
    data["category"] = data["category"].fillna("Uncategorized")
    data["payment_method"] = data["payment_method"].fillna("Unknown")

    # Missing or invalid amounts cannot be included in totals; fill with median.
    # If every amount is missing, use 0 as a safe fallback.
    median_amount = data["amount"].median()
    if pd.isna(median_amount):
        median_amount = 0.0
    data["amount"] = data["amount"].fillna(median_amount)

    # Missing/invalid dates are marked with NaT; retain row but flag it in README notes.
    # Negative values are invalid for an expense record; replace with NaN then median.
    data.loc[data["amount"] < 0, "amount"] = np.nan
    data["amount"] = data["amount"].fillna(data["amount"].median() if data["amount"].notna().any() else 0.0)

    return data.sort_values("date", na_position="last").reset_index(drop=True)

def analyze_expenses(clean_df: pd.DataFrame):
    category_totals = (
        clean_df.groupby("category", dropna=False)["amount"]
        .sum()
        .sort_values(ascending=False)
        .rename("total_expense")
        .reset_index()
    )
    return category_totals

def create_chart(category_totals: pd.DataFrame, output_path: Path):
    plt.figure(figsize=(9, 5))
    plt.bar(category_totals["category"], category_totals["total_expense"])
    plt.title("Category-wise Expense Totals")
    plt.xlabel("Expense Category")
    plt.ylabel("Total Expense (INR)")
    plt.xticks(rotation=30, ha="right")
    plt.grid(axis="y", linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()

def main():
    raw_df = pd.read_csv(INPUT_FILE)
    clean_df = clean_expenses(raw_df)
    totals = analyze_expenses(clean_df)

    clean_df.to_csv(CLEAN_FILE, index=False, date_format="%Y-%m-%d")
    totals.to_csv(SUMMARY_FILE, index=False)
    create_chart(totals, CHART_FILE)

    print("Expense analysis completed.")
    print(f"Original records: {len(raw_df)}")
    print(f"Cleaned records:  {len(clean_df)}")
    print(f"Total expenses:   Rs. {clean_df['amount'].sum():,.2f}")
    print("\\nCategory-wise totals:")
    print(totals.to_string(index=False))

if __name__ == "__main__":
    main()
