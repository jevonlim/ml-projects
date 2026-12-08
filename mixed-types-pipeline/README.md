# Mixed-types data pipeline

Synthetic customer dataset (numeric + categorical columns, missing values, a
planted outlier). Inspect it, build a ColumnTransformer + Ridge pipeline, and
compare scalers and outlier handling with cross-validation.

## Reproduce

    pip install numpy pandas scikit-learn
    python make_data.py         # creates mixed_types.csv (seed 7, 200 rows)
    python inspect_data.py      # prints every number used in the inspection note
    python compare_scalers.py   # split, pipeline, single-split + 5-fold CV results

## Files

- `make_data.py`: generates the dataset
- `inspect_data.py`: missing values, duplicates, categories, IQR outlier checks
- `compare_scalers.py`: Ridge pipeline on three versions, with CV and per-dollar coefficients
- `notes/data_inspection.md`: inspection findings and decisions

## Versions compared

| Version | Data                              | Scaler         |
| ------- | --------------------------------- | -------------- |
| A       | raw (outlier kept)                | StandardScaler |
| B       | raw (outlier kept)                | RobustScaler   |
| C       | clean (900,000 income set to NaN) | StandardScaler |

All three use the same train/test split and the same KFold object (5 folds,
seed 0). Imputing, scaling, and encoding happen inside the pipeline, so they
are fitted on training rows only.

## Key findings

Inspection (details in [notes/data_inspection.md](notes/data_inspection.md)):

- 43 of 200 rows have a missing value (age, income, city: 15 each), scattered
- income has one extreme value (900,000, row index 5), treated as a likely data
  error for this exercise; a second mild flag (11,228) is kept
- monthly_spend (the target) has 6 mildly flagged values; all kept
- customer_id is an arbitrary ID, so it is not a feature

Model results (copy from `compare_scalers.py` output):

- Baseline RMSE: [fill in]
- Single split vs 5-fold CV RMSE (mean ± std): A [fill in], B [fill in], C [fill in]
- Per-dollar income coefficient (true value in the data: 0.01): A [fill in], B [fill in], C [fill in]
- A and B agree: [fill in how many decimals]; linear fits are scale-equivariant,
  so the scaler alone barely changes the fitted model
- A vs C (outlier handling): [fill in, and say whether the gap exceeds the CV spread]

## Status

- [x] Data inspection
- [x] Train/test split and pipeline (impute, scale, encode, Ridge)
- [x] Compare StandardScaler vs RobustScaler with 5-fold CV RMSE
- [ ] Tune alpha with GridSearchCV
- [ ] Leakage demo (SelectKBest inside vs outside a Pipeline)
