## Data Inspection (200 rows, 8 columns)

- Numeric features: age, income, years_exp
- Categorical features: city (4 values), education (3 values)
- Binary flag (stored as int 0/1): has_car -> passthrough
- Target: monthly_spend (no missing values)
- Not features: customer_id (arbitrary ID), monthly_spend (target)
- Missing: age, income, city (15 each) -> impute inside the pipeline, median for age and income, most frequent for city
  
## Outlier: income
- IQR fences: High (99,251.5), Low (19,783.5)
- Max Outlier (Value 900,000): around 9X high IQR fence, 900,000 earner should spend unusually much, and this row's spend is typical, likely a data error
- Decision: NaN in df_clean, unchanged in df_raw.
- Min Outlier (Value 11,228), around 0.4 IQR below low IQR fence
- Decision: Keep the row, values are only mildly past the fence
- Count of Flagged Values: 2
  
## Outlier: years_exp, age
- 0 flagged (fences −2 to 86 and −17 to 47; observed 20 to 64 and 0 to 29)

## Outlier: monthly_spend
- IQR fences: High (1,715.74), Low (893.73)
- Max Outlier (1,771.84), distance from high IQR fence: 0.27 IQR, Min Outlier (821.09), distance from low IQR fence: 0.35 IQR
- Target is a mix of city/education/car effects, heavier tails are expected.
- Decision: keep all; deleting target would change what is evaluated
- Count of Flagged Values: 6
  
## Others
- Duplicated Rows: 0
- Duplicated customer_id: 0
- Typos in city categories: 0
- Typos in education categories: 0
- Complete Rows: 157
- Missing values each row:
  1 cell: 41 rows
  2 cells: 2 rows

## Additional
- df_clean: income has 16 missing (15 + the 900,000 set to NaN)
  
  
## Experiment (same split, same Ridge pipeline)
- A: df_raw + StandardScaler | B: df_raw + RobustScaler | C: df_clean + StandardScaler
- Rows removed: 0
- Compare 5-fold CV RMSE and the income coefficient across A, B, C
```