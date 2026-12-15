# How Much Can Feature Selection Leakage Inflate Accuracy on Pure Noise

Description: "Shows how selecting features before cross-validation inflates accuracy on random labels, and how a Pipeline fixes it."

Summary: Leaky overstated the score. Leaky scored about 75% and honest scored about 51% on random labels, an inflation of about 24 percentage points.

## Question

How much does selecting features before cross-validation inflate accuracy on random labels?

## Setup

1. Rows: 40
2. Features: 100, drawn from a normal distribution (mean 0, SD 1)
3. Labels: random 0/1 independent of the features
4. Selector: `SelectKBest` with k=5 and scoring function `f_classif`
5. Classifier: Logistic Regression
6. CV folds: 5-fold stratified CV (32 train/8 test per fold)
7. Number of seeds: 500

## Method

There are two versions in this experiment: leaky and honest. Both versions use identical folds, so the only difference is when feature selection happens. The leaky version runs SelectKBest on all rows, then cross-validates. In contrast, honest runs SelectKBest inside each fold, using only that fold's training rows, as part of a pipeline.

## Result

The histogram below compares cross-validated accuracy for the two versions over 500 random datasets. Per-seed results are saved in `results.csv`.

![Accuracy distribution of leaky vs honest](accuracy_distribution.png)

**Table 1.** Accuracy in %, over 500 seeds. Differences are in percentage points.

|                         |  mean |   std |  ste |
| :---------------------- | ----: | ----: | ---: |
| Leaky                   | 74.94 |  6.56 | 0.29 |
| Honest                  | 50.59 | 10.35 | 0.46 |
| Leaky - Honest (paired) | 24.34 |  8.81 | 0.39 |

Honest pipeline averaged 50.59% (chance is 50%) while leaky feature selection averaged 74.94% (inflation of about 24 percentage points).

Leaky beat honest on 499 out of 500 seeds.

Honest's mean has a gap of around 1.3 SE (0.59 / 0.46) from 50%.

## Interpretation

Because there are few rows relative to many features, some random columns match the label by chance. Selecting 5 of 100 picks those lucky columns.

As features carry no information and the classes are roughly balanced, guessing gets about half right.

When the feature selector sees the test rows' labels, accuracy is inflated even though the data is pure noise.

High accuracy doesn't necessarily mean that the model is better. Here it means that the score is overstated: the features were picked using test labels, so the result would not hold on new data.

## Limitations

Labels are random only (no real signal), and the effect size depends on rows, features, and k.

The experiment uses one selector (SelectKBest, k=5) and one classifier (Logistic Regression, default settings), so it does not show whether other choices behave differently. The classifier was also not tuned for this dataset.

The number of samples is also relatively small (40 rows), which gives noisier estimates in comparison to a larger dataset.

## How to reproduce

Tested with Python 3.14.3

```bash
pip install -r requirements.txt
python app.py
```

## Repo structure

```text
feature-selection-leakage/
|-- app.py                      # runs the experiment, show and save plot and results
|-- requirements.txt            # package versions used
|-- results.csv                 # per-seed accuracies (leaky, honest, difference)
|-- accuracy_distribution.png   # histogram used in this README
`-- README.md
```
