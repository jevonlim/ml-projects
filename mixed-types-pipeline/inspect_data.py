import numpy as np
import pandas as pd

def iqr_low_high(data):
    q1, q3 = data.quantile([0.25, 0.75])
    iqr = q3 - q1
    low = q1 - 1.5 * iqr
    high = q3 + 1.5 * iqr
    return low, high, iqr

df = pd.read_csv("mixed_types.csv")

print("=== OVERVIEW ===")
df.info() # Quick overview
print(df.describe()) # Look at statistical data
print(df.nunique()) # Count unique values per column

print("\n=== MISSING ===")
print(df.isna().sum()) # Check null values per column
print(df.isna().sum(axis=1).value_counts().sort_index())

print("\n=== DUPLICATES ===")
print("duplicated rows (ignoring ID):", df.drop(columns="customer_id").duplicated().sum())
print("customer_id unique:", df["customer_id"].is_unique)

print("\n=== CATEGORIES ===")
for col in ["city", "education"]:
    print(df[col].value_counts(dropna=False), "\n")

print("=== OUTLIERS (1.5 x IQR) ===")
for col in ["age", "income", "years_exp", "monthly_spend"]:
    low, high, iqr = iqr_low_high(df[col])
    n_high = (df[col] > high).sum()
    n_low = (df[col] < low).sum()
    print(f"{col}: fences {low:,.2f} to {high:,.2f} | {n_high} high, {n_low} low")
    if n_high:
        print(f"   max {df[col].max():,.2f} is {(df[col].max() - high) / iqr:.2f} IQR above the fence")
    if n_low:
        print(f"   min {df[col].min():,.2f} is {(low - df[col].min()) / iqr:.2f} IQR below the fence")

