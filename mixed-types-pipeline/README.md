# Mixed-types data pipeline

Synthetic customer dataset (numeric + categorical columns, missing values, a
planted outlier). Inspect it, build a ColumnTransformer + Ridge pipeline, and
compare scalers and outlier handling. Tune alpha by cross-validation on the training rows, then score once on the test rows.

## Reproduce

    pip install numpy pandas scikit-learn
    python make_data.py         # creates mixed_types.csv (seed 7, 200 rows)
    python inspect_data.py      # prints every number used in the inspection note
    python compare_scalers.py   # tunes alpha, scores on test rows, and print coefficients

## Files

- `make_data.py`: generates the dataset
- `inspect_data.py`: missing values, duplicates, categories, IQR outlier checks
- `compare_scalers.py`: Tunes alpha with GridSearchCV on training rows, scores once on the test rows, and reports per-unit coefficients
- `notes/data_inspection.md`: inspection findings and decisions

## Versions compared

| Version | Data                              | Scaler         |
| ------- | --------------------------------- | -------------- |
| A       | raw (outlier kept)                | StandardScaler |
| B       | raw (outlier kept)                | RobustScaler   |
| C       | clean (900,000 income set to NaN) | StandardScaler |

All three use the same train/test split and the same KFold object (5 folds,
seed 0). Alpha is tuned per group. Imputing, scaling, and encoding happen inside the pipeline, so they
are fitted on training rows only.

## Key findings

Inspection (details in [notes/data_inspection.md](notes/data_inspection.md)):

- 43 of 200 rows have a missing value (age, income, city: 15 each), scattered
- income has one extreme value (900,000, row index 5), treated as a likely data
  error for this exercise; a second mild flag (11,228) is kept

- monthly_spend (the target) has 6 mildly flagged values; all kept
- customer_id is an arbitrary ID, so it is not a feature
- income outlier data of 900,000 are located in test rows

Model results:

- Baseline RMSE: 175.3
- Best Alpha: 0.1 for all three versions
- Test RMSE vs search CV RMSE (mean): A: 1362.808 vs 57.918, B: 1362.163 vs 57.920, C: 64.600 vs 57.918
- Per-dollar income coefficient (true value in the data: 0.01): A: 0.01007, B: 0.01006, C: 0.01007
- A and B agree to within 0.3% on every numeric coefficient (relative differences: 0.254%, 0.05%, 0.191%), with B's slightly smaller. The gap likely comes from Ridge applying the same alpha to differently scaled columns (StandardScaler divides by std, RobustScaler by larger IQR), so the scaler alone barely changes the fitted model.
- A vs C (outlier handling): The outlier landed on test index, due to randomness from train_test_split. A's and C's search CV RMSEs are identical because their training rows are identical. 
  What differs between them is the test_rmse. C's and A's test RMSE are 64.6 and 1362.8, A's being about 8 times the baseline of 175.3.
      This run can't tell whether the outlier damages the fit, because it never entered the training rows.

## Status
- [x] Data Inspection
- [x] Train/test split and pipeline (impute, scale, encode, Ridge)
- [x] Compare StandardScaler vs RobustScaler with 5-fold CV RMSE
- [x] Tune alpha with GridSearchCV
- [ ] Leakage demo (SelectKBest inside vs outside a Pipeline)
