import numpy as np
import pandas as pd

rng = np.random.default_rng(7)
n = 200

df = pd.DataFrame({
    "customer_id": np.arange(1000, 1000 + n),                      # useless ID
    "age":         rng.integers(20, 65, n).astype(float),          # numeric
    "income":      rng.normal(60000, 15000, n).round(),            # numeric
    "years_exp":   rng.integers(0, 30, n).astype(float),           # numeric
    "city":        rng.choice(["London", "Paris", "Tokyo", "Berlin"], n),   # category
    "education":   rng.choice(["school", "bachelor", "master"], n),         # category
    "has_car":     rng.integers(0, 2, n),                          # already 0/1
})

# target: monthly spending, with real effects from several columns
city_effect = df["city"].map({"London": 150, "Paris": 80, "Tokyo": 120, "Berlin": 0})
edu_effect  = df["education"].map({"school": 0, "bachelor": 60, "master": 130})
df["monthly_spend"] = (
    500 + 0.01 * df["income"] + 4 * df["years_exp"]
    + city_effect + edu_effect + 50 * df["has_car"]
    + rng.normal(0, 40, n)
)

# plant an outlier, then punch holes (missing values)
df.loc[5, "income"] = 900000
for col in ["age", "income", "city"]:
    holes = rng.choice(n, size=15, replace=False)
    df.loc[holes, col] = np.nan

df.to_csv("mixed_types.csv", index=False)

