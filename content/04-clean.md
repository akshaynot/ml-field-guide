@chapter id=clean n=4 color=#00a05a title="Missing Values, Outliers & Feature Construction" short="Data cleaning" viz=missing vp={"mode":"mean"}
cap: A table with gaps (red) that get filled with imputed values (green).
---
Real data has holes and extremes. This line covers the full toolkit for **missing data** — dropping rows, simple imputation, indicator flags, random sampling, KNN and MICE — and for **outliers**: z-score, IQR and percentile methods, with trimming or capping. It ends with **feature construction and splitting**: making new, more informative columns.

@page v=35 viz=missing title="Missing data part 1: complete-case analysis" vp={"mode":"cca"}
cap: Rows with any gap slide out of the table — that's complete-case analysis.
---
**Complete-case analysis (CCA)**, also called list-wise deletion, simply **drops every row that has a missing value** in the columns you care about.

## Why data goes missing

- **MCAR** — missing completely at random: a sensor glitch. Dropping rows doesn't bias the data.
- **MAR** — missing at random given other columns: younger users skip the income field.
- **MNAR** — missing not at random: high earners hide their income. The missingness itself carries information.

CCA is only safe under **MCAR**.

## Rules of thumb

- Use CCA when a column has **less than ~5% missing** and data looks MCAR.
- Compare distributions **before and after** dropping: histograms and category shares should barely change.
- Never use it if production data will also have missing values — the model must handle them then too.

```python
missing = df.isna().mean() * 100
cols = [c for c in df.columns if 0 < missing[c] < 5]
new_df = df.dropna(subset=cols)
print(len(new_df) / len(df))                      # share of rows kept

# check the distribution didn't change
ax = df["training_hours"].plot.kde(label="original")
new_df["training_hours"].plot.kde(ax=ax, label="after CCA"); ax.legend()
```

KEY: CCA drops incomplete rows — simple and exact, but wasteful.
KEY: Only appropriate for MCAR data with small missing shares.
KEY: Always compare distributions before and after.

@page v=36 viz=missing title="Missing numerical data: SimpleImputer" vp={"mode":"mean"}
cap: Missing numeric cells are filled with the column's mean or median.
---
**Univariate imputation** fills a missing numeric value using only that column.

## Mean / median imputation

Replace NaN with the column mean (roughly normal data) or median (skewed data, outliers). Easy and fast — but it **shrinks the variance**, distorts the distribution (a spike at the mean) and weakens correlations with other columns. Use it when <5% is missing.

## Arbitrary-value imputation

Fill with a value that can't occur — −1, 999 — so the model can learn "this was missing". Useful when data is MNAR; works well with trees.

## End-of-distribution imputation

A principled arbitrary value: $\mu + 3\sigma$ (normal data) or $Q_3 + 1.5\,\text{IQR}$ (skewed).

```python
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer

ct = ColumnTransformer([
    ("age", SimpleImputer(strategy="median"), ["Age"]),
    ("fare", SimpleImputer(strategy="mean"), ["Fare"]),
    ("cabins", SimpleImputer(strategy="constant", fill_value=-1), ["CabinNum"]),
], remainder="passthrough")
ct.fit(X_tr)
ct.named_transformers_["age"].statistics_      # the learned median
```

Always compute the fill value on **training data** only. Check the effect on variance (`X.var()`), the KDE plot, and the covariance with other columns.

KEY: Mean for symmetric data, median for skewed; arbitrary values flag missingness.
KEY: Simple imputation reduces variance and correlations — check the damage.

@page v=37 viz=missing title="Missing categorical data" vp={"mode":"cat"}
cap: Missing labels are filled with the most frequent category or a new "Missing" label.
---
For categorical columns there are two standard choices.

## Most-frequent (mode) imputation

Fill with the most common category. Fine when few values are missing and one category clearly dominates. If many values are missing, it inflates the mode and distorts relationships.

## Missing-category imputation

Treat "missing" as its own category — `"Missing"`. This keeps the information that the value was absent, which often matters (MNAR). The usual choice when more than ~10% is missing.

```python
from sklearn.impute import SimpleImputer
mode_imp = SimpleImputer(strategy="most_frequent")
miss_imp = SimpleImputer(strategy="constant", fill_value="Missing")

X_tr[["GarageQual"]] = miss_imp.fit_transform(X_tr[["GarageQual"]])
X_tr["GarageQual"].value_counts(normalize=True)   # compare with the original shares
```

To judge the effect, compare the target distribution (e.g. house price KDE) for each category before and after imputation — the imputed category shouldn't look wildly different from the one it joined.

KEY: Mode imputation for small, dominant-category gaps.
KEY: A "Missing" category preserves the missingness signal.

@page v=38 viz=missing title="Missing indicator and random-sample imputation" vp={"mode":"indicator"}
cap: A new 0/1 column flags exactly which rows were missing before imputation.
---
## Random-sample imputation

Fill each missing value with a **random draw from the observed values** of the same column. Unlike mean imputation, it **preserves the distribution and variance**. Downsides: randomness (set a seed so the same row always gets the same value in production), and it can weaken correlations.

```python
X_tr["Age_imputed"] = X_tr["Age"]
n_miss = X_tr["Age"].isna().sum()
X_tr.loc[X_tr["Age"].isna(), "Age_imputed"] = (
    X_tr["Age"].dropna().sample(n_miss, random_state=0).to_numpy()
)
```

For deployment, seed the draw with something stable about the row (e.g. a hash of its other values) so predictions are reproducible.

## Missing indicator

Add a binary column: 1 if the original value was missing. Combined with any imputer, it lets the model learn whether missingness itself predicts the target — for example, a missing cabin number on the Titanic correlates with lower survival.

```python
from sklearn.impute import SimpleImputer, MissingIndicator
SimpleImputer(strategy="mean", add_indicator=True).fit_transform(X_tr[["Age", "Fare"]])
MissingIndicator().fit_transform(X_tr)       # just the flags
```

KEY: Random-sample imputation keeps the distribution's shape.
KEY: `add_indicator=True` lets the model learn from missingness.

@page v=39 viz=missing title="KNN imputer" vp={"mode":"knn"}
cap: Each gap is filled from the k most similar rows (amber links).
---
**Multivariate imputation** uses other columns to estimate a missing value. **KNNImputer** finds the $k$ rows most similar to the incomplete row (using the columns that are present) and fills the gap with their (optionally distance-weighted) average.

## Distance with missing values

scikit-learn uses `nan_euclidean` distance — it ignores coordinates where either point is missing and scales up the rest:

$$d(a,b) = \sqrt{\frac{\text{total coords}}{\text{present coords}} \sum_{\text{present}} (a_i-b_i)^2}$$

```python
from sklearn.impute import KNNImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

imp = make_pipeline(StandardScaler(), KNNImputer(n_neighbors=3, weights="distance"))
X_tr_imp = imp.fit_transform(X_tr[["Age", "Pclass", "Fare"]])
```

Scale first, otherwise big-valued columns dominate the distance.

## Trade-offs

More accurate than mean imputation because it uses relationships between columns. But slow on large data (it must store the training set and search it for every prediction) and memory-hungry.

KEY: KNNImputer averages the k nearest rows.
KEY: Scale features first; expect it to be slow on big data.

@page v=40 viz=missing title="MICE: iterative imputer" vp={"mode":"mice"}
cap: The imputer sweeps column by column, re-predicting each gap from the others, for several rounds.
---
**MICE** (Multivariate Imputation by Chained Equations) treats each column with gaps as a regression target, predicted from the other columns, and **iterates** until values settle.

## The algorithm

1. Fill every missing value with the column mean (a rough start).
2. For column 1: set its imputed values back to missing, train a regression model on rows where it's known (using all other columns), predict the missing ones.
3. Repeat for column 2, 3, … using the latest values of the others.
4. That's one **iteration**. Repeat until the imputed values change very little (typically 5–10 rounds).

It works best when data is **MAR** — the other columns really explain the missing one.

```python
from sklearn.experimental import enable_iterative_imputer   # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.linear_model import BayesianRidge

mice = IterativeImputer(estimator=BayesianRidge(), max_iter=10, random_state=0)
X_tr_imp = mice.fit_transform(X_tr)
X_te_imp = mice.transform(X_te)
```

Swap the estimator for `RandomForestRegressor` or `KNeighborsRegressor` to capture non-linear relationships ("MissForest"-style). Slower than simple imputers but usually the most accurate.

KEY: MICE predicts each incomplete column from the others, repeating for several rounds.
KEY: IterativeImputer still needs the `enable_iterative_imputer` import.

@page v=41 viz=outliers title="What are outliers?" vp={"mode":"intro"}
cap: Most points sit in the bulk of the distribution; a few (red) lie far outside the fences.
---
An **outlier** is an observation that differs significantly from the rest. It might be an error (age = 999), a rare but genuine event (a billionaire's income), or exactly what you're looking for (fraud).

## Why they matter

- **Sensitive models**: linear and logistic regression (one point can tilt the line), AdaBoost (it focuses on hard points), KNN, K-Means, anything using the mean or variance.
- **Robust models**: tree-based models and ensembles of trees barely notice.

## What to do

| Action | Meaning |
|---|---|
| **Trim** | Delete the rows. Simple, loses data. |
| **Cap (winsorize)** | Replace values beyond a limit with the limit. Keeps rows. |
| **Treat as missing** | Then impute. |
| **Discretize** | Bin the feature; outliers land in the edge bins. |
| **Keep** | If they are real and important (fraud, anomaly detection). |

## How to detect them

- **Normal data** → z-score (next stop).
- **Skewed data** → IQR / box plot.
- **Any data** → percentiles.
- Many dimensions → model-based detectors such as `IsolationForest`, `LocalOutlierFactor`, or DBSCAN noise points (Line 15).

KEY: Outliers can be errors, rare truths, or the signal itself — decide which before acting.
KEY: Trim, cap, impute or keep; trees are robust, linear models are not.

@page v=42 viz=outliers title="Outlier detection with z-scores" vp={"mode":"z"}
cap: Points beyond ±3 standard deviations (red walls) are flagged and removed.
---
If a feature is roughly **normally distributed**, about 99.7% of values lie within three standard deviations of the mean. Points outside are outliers.

$$z = \frac{x-\mu}{\sigma}, \qquad \text{outlier if } |z| > 3$$

```python
mu, sd = df["cgpa"].mean(), df["cgpa"].std()
upper, lower = mu + 3 * sd, mu - 3 * sd

# trimming
trimmed = df[(df["cgpa"] >= lower) & (df["cgpa"] <= upper)]

# capping
df["cgpa_capped"] = df["cgpa"].clip(lower, upper)
```

## Caveats

- Only valid for (near-)normal data — check skew first.
- The mean and σ are themselves pulled by outliers; for small samples a **modified z-score** using the median and MAD is more robust: $M = 0.6745\,(x - \tilde x)/\text{MAD}$, outlier if $|M| > 3.5$.
- Compute limits on training data only.

KEY: |z| > 3 flags outliers in normal data.
KEY: Trim with boolean masks, cap with `.clip`.

@page v=43 viz=outliers title="Outlier detection with the IQR method" vp={"mode":"iqr"}
cap: The box spans Q1 to Q3; fences sit 1.5 × IQR beyond it. Points outside the fences are outliers.
---
For **skewed** data, use quartiles instead of the mean. This is exactly what a box plot draws.

$$\text{IQR} = Q_3 - Q_1,\qquad \text{lower} = Q_1 - 1.5\,\text{IQR},\qquad \text{upper} = Q_3 + 1.5\,\text{IQR}$$

```python
q1, q3 = df["placement_exam_marks"].quantile([0.25, 0.75])
iqr = q3 - q1
lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr

trimmed = df[df["placement_exam_marks"].between(lower, upper)]
df["marks_capped"] = df["placement_exam_marks"].clip(lower, upper)
```

Using 3 × IQR instead of 1.5 flags only **extreme** outliers. If `lower` is below the minimum possible value (marks can't be negative), only the upper fence matters.

KEY: Fences at Q1 − 1.5·IQR and Q3 + 1.5·IQR; robust to skew.
KEY: The same rule your box plot uses.

@page v=44 viz=outliers title="Percentile method and winsorization" vp={"mode":"pct"}
cap: The red extreme points slide inward to the 1st and 99th percentile limits — capping, not deleting.
---
The **percentile method** sets limits at chosen percentiles, typically the 1st and 99th (or 5th and 95th). It works for any distribution.

**Winsorization** caps values at those percentiles instead of deleting them, keeping every row.

```python
lo, hi = df["height"].quantile([0.01, 0.99])
trimmed = df[df["height"].between(lo, hi)]          # trimming
df["height_w"] = df["height"].clip(lo, hi)           # winsorization

from scipy.stats.mstats import winsorize
df["height_w2"] = winsorize(df["height"], limits=[0.01, 0.01])
```

## Choosing the limits

Symmetric limits are customary, but use your judgement: if only very tall values are errors, cap just the top. Always compute limits on the training data and reuse them on new data — otherwise a test-time batch would get its own, different caps.

KEY: Percentile limits work on any distribution.
KEY: Winsorization caps extremes and keeps all rows.

@page v=45 viz=encode title="Feature construction and feature splitting" vp={"mode":"construct"}
cap: Two columns, siblings/spouses and parents/children, combine into one family-size feature.
---
**Feature construction** creates new features from existing ones using domain knowledge. It's where human insight beats brute-force algorithms.

## Construction examples

- Titanic: `family_size = SibSp + Parch + 1`, then bucket it: alone (1), small (2–4), large (5+). Survival depends strongly on these buckets.
- Real estate: `price_per_sqft = price / area`.
- E-commerce: `avg_order_value = revenue / orders`.
- Time: `days_between = delivered − ordered`.

## Feature splitting

Break one column into several meaningful parts:

- Name "Braund, **Mr.** Owen Harris" → `title` = Mr (titles encode age, sex and status).
- Address → city, state, pincode.
- "2026-08-15 18:30" → date parts (Line 3).

```python
df["family_size"] = df["SibSp"] + df["Parch"] + 1
df["family_type"] = pd.cut(df["family_size"], [0, 1, 4, 20], labels=["alone", "small", "large"])
df["title"] = df["Name"].str.split(", ").str[1].str.split(".").str[0]
df["is_married"] = (df["title"] == "Mrs").astype(int)
```

Measure each new feature: does cross-validated accuracy go up? Keep only those that help.

KEY: Construct features that encode domain knowledge (ratios, sums, differences, flags).
KEY: Split compound columns (names, addresses, timestamps) into parts.
KEY: Validate every new feature with cross-validation.
