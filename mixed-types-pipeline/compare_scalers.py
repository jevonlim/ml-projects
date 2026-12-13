"""Compare StandardScaler vs RobustScaler on a mixed-types dataset.

Versions:
    A: raw data + StandardScaler
    B: raw data + RobustScaler
    C: clean data + StandardScaler

Evaluation: Use different data from each group to get average search_cv_rmse (from 5 folds of training data), then alpha with the best search_cv_rmse will be picked as the best alpha.
Use this alpha to calculate test rmse score. Then, report per group search_cv_rmse, alpha and test_rmse and report coefficient table (per unit for numerical data)
Input: mixed_types.csv (made by make_data.py). Findings: notes/data_inspection.md
"""


import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, KFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, RobustScaler, OneHotEncoder
from sklearn.metrics import mean_squared_error
from sklearn.linear_model import Ridge

# --- Configuration ---
SEED = 0
INCOME_UPPER_FENCE = 99_251.5  # Q3 + 1.5*IQR, from inspection note, calculated from 200 rows
# Problem: IQR upper fence was calculated from 200 rows which included the test rows, and so is not independent of the test set.
# 900,000 is still about 9 times of either fence (income iqr upper fence is calculated below). So, it will not change whether it's flagged (both fence flagged count are 1, proved below)
# In real project, it is better to calculate any statistical value from training rows only, should be independent of the test set.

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

# Split train and test data, train data should be independent from test data
train_idx, test_idx = train_test_split(df_raw.index, test_size=0.2, random_state=SEED)

# Finding the income outlier, training or testing index.
# If it is in training index, it will affect both the coefficients size and the final score.
# If it is in testing index, it will only affect the final score

# Calculate income upper fence to determine whether calculating IQR upper fence from 200 rows is acceptable or not
q1, q3 = df_raw.loc[train_idx, "income"].quantile([0.25, 0.75])
iqr = q3 - q1
inc_train_upp_fence = q3 + 1.5 * iqr # 102,231.5, # Acceptable, IQR upper fence from 160 training rows is 102,231.5 which is 2,980 higher than the IQR upper fence from 200 data (99,251.5)
n_inc_flagged_200 = len(df_raw.loc[(df_raw["income"] > INCOME_UPPER_FENCE)]) # result: 1
n_inc_flagged_160 = len(df_raw.loc[(df_raw["income"] > inc_train_upp_fence)]) # result: 1
assert n_inc_flagged_200 == 1 and n_inc_flagged_160 == 1, f"Total Income Flagged from 200 rows is {n_inc_flagged_200}, from 160 rows is {n_inc_flagged_160}. outcome is different from inspection result which found that only 1 data is flagged, check the validity of inspection inspect_data.py"

inc_outlier_idx = df_raw.loc[(df_raw["income"] > INCOME_UPPER_FENCE)].index.tolist()[0] # .index returns pandas index, tolist() turns index into list, and list[0] grab one plain number which will be used in the next code
which_group = "train" if inc_outlier_idx in train_idx else "test"

print(f"Income Outlier Data located at row index {inc_outlier_idx} and {which_group} index")

# Divide experiment into group A,B,C to compare the model RMSE and coefficients
groups = {
    "A": (StandardScaler(), df_raw), # (standard scaler + df_raw)
    "B": (RobustScaler(), df_raw), # (robust scaler + df_raw)
    "C": (StandardScaler(), df_clean) # (standard scaler + df_clean)
}

y_train, y_test = df_raw.loc[train_idx, TARGET], df_raw.loc[test_idx, TARGET]

# Include baseline RMSE as the standard for the model
baseline = np.sqrt(mean_squared_error(y_test, np.full(len(y_test), np.mean(y_train))))
print(f"BASELINE RMSE: {baseline:.1f}")

cv = KFold(n_splits=5, shuffle=True, random_state=SEED)

group_results = {
    "name": [],
    "search_cv_rmse": [],
    "alpha": [],
    "test_rmse": [],
}
coef_table_final = {
    "name": [],
    "table": [],
} # stores coefficient values for three groups

param_grid = {"ridge__alpha": np.logspace(-3, 3, num=7)} # This param grid is used to find the best alpha for each group


for name, (scaler, df) in groups.items():
    x_tr = df.loc[train_idx, FEATURES]
    x_ts = df.loc[test_idx, FEATURES]

    group_results["name"].append(name)
    prep = make_preprocess(scaler)
    start_model = Pipeline([("prep", prep), ("ridge", Ridge(alpha=1))])
    # Using GridSearchCV to find the best alpha for each model, so that each model's RMSE shows the best version
    search = GridSearchCV(start_model, param_grid, cv=cv, scoring="neg_root_mean_squared_error")
    search.fit(x_tr, y_train)

    group_results["search_cv_rmse"].append(-search.best_score_)
    best_model = search.best_estimator_

    feature_names = best_model["prep"].get_feature_names_out()
    coef = best_model["ridge"].coef_
    coef_table = pd.Series(coef, index=feature_names)
    # Store coefficients of each group in pandas dataframe, wrap it up into tuple (name, df), append it to list, lastly do per unit comparison at the end
    per_unit_coef_table = coef_table.copy()
    scale = best_model["prep"].named_transformers_["num"]["scale"].scale_

    labels = [f"num__{c}" for c in NUM_COLS]
    per_unit_coef_table.loc[labels] /= scale
    coef_table_final["name"].append(name)
    coef_table_final["table"].append(per_unit_coef_table) # include name in the list as index for coefficient table

    best_params = search.best_params_
    group_results["alpha"].append(best_params["ridge__alpha"])

    pred = best_model.predict(x_ts)
    test_rmse = np.sqrt(mean_squared_error(y_test, pred))

    group_results["test_rmse"].append(test_rmse)

    # Leakage check: imputer medians must equal the TRAINING rows' medians
    imp_median = best_model["prep"].named_transformers_["num"]["imp"].statistics_
    pd_median = x_tr.loc[:,NUM_COLS].median().to_numpy()
    assert np.allclose(imp_median, pd_median), "Imputer medians differ from the training rows median" # fails loudly if differ

print("==========")
print("GROUP RESULTS")
group_results_df = pd.DataFrame(group_results).round(3)
print(group_results_df)

print("==========")
coef_orig_unit_table = pd.DataFrame(coef_table_final["table"], index=coef_table_final["name"]).T
print("COEFFICIENT TABLE COMPARISON (per unit for numerical data)")
print(coef_orig_unit_table.round(8))

