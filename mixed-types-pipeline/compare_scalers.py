"""Compare StandardScaler vs RobustScaler on a mixed-types dataset.

Versions:
    A: raw data + StandardScaler
    B: raw data + RobustScaler
    C: clean data + StandardScaler

Evaluation: one 80/20 split, then 5-fold cross validation with shared folds.
Input: mixed_types.csv (made by make_data.py). Findings: notes/data_inspection.md
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, RobustScaler, OneHotEncoder
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.linear_model import Ridge

# --- Configuration ---
SEED = 0
INCOME_UPPER_FENCE = 99_251.5  # Q3 + 1.5*IQR, from inspection note

NUM_COLS = ["age", "income", "years_exp"]
CAT_COLS = ["city", "education"]
FEATURES = NUM_COLS + CAT_COLS + ["has_car"]
TARGET = "monthly_spend"

# Impute before scaling/encoding (they can't handle NaN); fitted inside the pipeline so only training rows set the median
def make_preprocess(scaler):
    numerical_branch = Pipeline([("imp", SimpleImputer(strategy="median")), ("scale", scaler)])
    categorical_branch = Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore"))])

    return ColumnTransformer([
        ("num", numerical_branch, NUM_COLS),
        ("cat", categorical_branch, CAT_COLS)
    ], remainder="passthrough")

# df_raw: keep 900,000 income for comparison
df_raw = pd.read_csv("mixed_types.csv")

# df_clean: replace 900,000 with nan
df_clean = df_raw.copy()
df_clean.loc[(df_clean["income"] > INCOME_UPPER_FENCE), "income"] = np.nan

# Divide train and test data by index
train_idx, test_idx = train_test_split(df_raw.index, test_size=0.2, random_state=SEED)

# Divide experiment into groups for analysis
groups = {
    "A (standard scaler + df_raw)": (StandardScaler(), df_raw),
    "B (robust scaler + df_raw)": (RobustScaler(), df_raw),
    "C (standard scaler + df_clean)": (StandardScaler(), df_clean)
}

y_train, y_test = df_raw.loc[train_idx, TARGET], df_raw.loc[test_idx, TARGET]

# Baseline RMSE
baseline = np.sqrt(mean_squared_error(y_test, np.full(len(y_test), np.mean(y_train))))
print(f"== BASELINE RMSE == : {baseline:.1f}")
print()

cv = KFold(n_splits=5, shuffle=True, random_state=SEED)

per_unit_table = {}

for name, (scaler, df) in groups.items():
    x = df[FEATURES]
    y = df[TARGET]
    x_tr = df.loc[train_idx, FEATURES]
    x_ts = df.loc[test_idx, FEATURES]

    prep = make_preprocess(scaler)
    model = Pipeline([("prep", prep), ("ridge", Ridge(alpha=1))])
    model.fit(x_tr, y_train)

    pred = model.predict(x_ts)
    rmse = np.sqrt(mean_squared_error(y_test, pred))

    # 5-fold CV on all rows; same folds for every version
    cv_score = -cross_val_score(model, x, y, cv=cv, scoring="neg_root_mean_squared_error")
    print(f"=== GROUP {name} ===")
    print(f"Single split RMSE: {rmse:.1f}, R2 Score: {r2_score(y_test, pred):.2f}, 5-fold CV RMSE: {np.mean(cv_score):.1f} ± {np.std(cv_score):.1f}")
    print()

    # Create coefficient table for each group
    feature_names = model["prep"].get_feature_names_out()
    coef = model["ridge"].coef_
    scale = model["prep"].named_transformers_["num"]["scale"].scale_
    coef_table = pd.Series(coef, index=feature_names)
    per_unit = coef_table[[f"num__{c}" for c in NUM_COLS]] / scale
    per_unit_table[name] = per_unit

    print("=== COEFFICIENT TABLE ===")
    print(coef_table)
    print()

    # Leakage check: imputer medians must equal the TRAINING rows' medians

    imp_median = model["prep"].named_transformers_["num"]["imp"].statistics_
    pd_median = x_tr.loc[:,NUM_COLS].median().to_numpy()
    assert np.allclose(imp_median, pd_median), "Imputer medians differ from the training rows' median" # fails loudly if differ

    print(f"Imputer Median: {imp_median}")
    print(f"Pandas Median: {pd_median}")
    print("======================================")
    print()

print("=== PER UNIT COEFFICIENT TABLE COMPARISON ===")
print(pd.DataFrame(per_unit_table).round(5))

