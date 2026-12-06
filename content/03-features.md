@chapter id=fe n=3 color=#ffb400 fg=#101418 title="Feature Engineering" short="Feature engineering" viz=flow vp={"mode":"pipe"}
cap: A preprocessing pipeline — impute, encode, scale — feeding the model.
---
Feature engineering is the craft of turning raw columns into inputs a model can learn from. This line covers **feature transformation**: scaling numbers, encoding categories, fixing skewed distributions, binning, and handling messy mixed and date columns. It also introduces the two scikit-learn tools that make all of this reliable: **ColumnTransformer** and **Pipeline**.

@page v=23 viz=flow title="What is feature engineering?" vp={"mode":"pipe"}
cap: Raw columns flow through transformation steps before reaching the model.
---
**Feature engineering** uses domain knowledge to create, transform and select features so that ML algorithms work better. Andrew Ng put it bluntly: applied ML is basically feature engineering.

## The four parts

1. **Feature transformation** — change values so models can use them:
   - *Missing value imputation* (Line 4)
   - *Handling categorical features* — encoding text labels as numbers
   - *Outlier detection* (Line 4)
   - *Feature scaling* — put features on comparable scales
2. **Feature construction** — create new features from existing ones (e.g. family size = siblings + parents + 1).
3. **Feature selection** — keep only useful features: fewer columns, less noise, faster training.
4. **Feature extraction** — derive a smaller set of new features that captures most information (PCA, Line 5).

## Why it matters

Good features make simple models strong; bad features make every model weak. A linear model can't see that `price / area` matters unless you create it. Distance-based models (KNN, SVM) and gradient descent struggle when one feature is in thousands and another in fractions.

KEY: Transformation, construction, selection and extraction are the four parts.
KEY: Better features usually beat a fancier algorithm.

@page v=24 viz=scale title="Feature scaling: standardization" vp={"mode":"std"}
cap: The raw cloud (offset and stretched) slides to the origin and becomes unit variance in both directions.
---
Features measured in different units (age in years, salary in rupees) have wildly different ranges. Algorithms based on **distances** (KNN, K-Means, SVM) or **gradient descent** (linear and logistic regression, neural networks) are dominated by the largest-scale feature unless you scale.

**Standardization** (z-score scaling) centres each feature at 0 and gives it standard deviation 1:

$$x' = \frac{x - \mu}{\sigma}$$

The shape of the distribution does not change — only its location and spread.

```python
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=0)
scaler = StandardScaler().set_output(transform="pandas")
X_tr_s = scaler.fit_transform(X_tr)      # learn μ and σ from TRAIN only
X_te_s = scaler.transform(X_te)          # reuse them on test
scaler.mean_, scaler.scale_
```

## When scaling matters (and when it doesn't)

| Needs scaling | Doesn't care |
|---|---|
| KNN, K-Means, SVM, PCA | Decision trees |
| Linear/logistic regression with gradient descent or regularisation | Random forests, gradient boosting, XGBoost |
| Neural networks | Naive Bayes |

Outliers still affect the mean and σ — consider RobustScaler if you have many (next stop).

KEY: Standardize: subtract mean, divide by standard deviation.
KEY: Fit the scaler on training data only, then transform test data.
KEY: Trees don't need scaling; distance and gradient-based models do.

@page v=25 viz=scale title="Feature scaling: normalization" vp={"mode":"minmax"}
cap: Min-max scaling squeezes every feature into the box [0, 1].
---
**Normalization** rescales values into a fixed range. scikit-learn offers several flavours.

## Min-max scaling

$$x' = \frac{x - x_{min}}{x_{max} - x_{min}} \in [0, 1]$$

Good when you know the bounds (pixel intensities 0–255) and for neural nets; very sensitive to outliers.

## Mean normalization

$$x' = \frac{x - \mu}{x_{max} - x_{min}} \in [-1, 1]$$

(Rarely used; no dedicated sklearn class.)

## Max-abs scaling

$$x' = \frac{x}{|x|_{max}} \in [-1, 1]$$

Keeps zeros as zeros, so it's the choice for **sparse data**.

## Robust scaling

$$x' = \frac{x - \text{median}}{\text{IQR}}$$

Uses statistics that outliers barely move. Choose it when your data has outliers.

```python
from sklearn.preprocessing import MinMaxScaler, MaxAbsScaler, RobustScaler
MinMaxScaler(feature_range=(0, 1)).fit_transform(X_tr)
MaxAbsScaler().fit_transform(X_sparse)
RobustScaler(quantile_range=(25.0, 75.0)).fit_transform(X_tr)
```

## Standardization or normalization?

Default to **StandardScaler**. Use MinMax when an algorithm needs bounded inputs, MaxAbs for sparse matrices, Robust when outliers are present. Try both if unsure — it's a hyperparameter.

KEY: MinMax → [0, 1]; MaxAbs → [−1, 1] and sparse-safe; Robust → median/IQR, outlier-resistant.
KEY: StandardScaler is the usual default.

@page v=26 viz=encode title="Encoding categorical data: ordinal and label encoding" vp={"mode":"ordinal"}
cap: Ordered categories (Poor < Good < Excellent) become heights 0, 1, 2 — the order is preserved.
---
Models need numbers. Categorical data comes in two kinds:

- **Nominal** — no order: colour, city, gender.
- **Ordinal** — a natural order: education (school < UG < PG), review (Poor < Average < Good).

## Ordinal encoding (for input features)

Map categories to integers **in their true order** — and tell the encoder the order, or it will sort alphabetically.

```python
from sklearn.preprocessing import OrdinalEncoder
oe = OrdinalEncoder(categories=[["Poor", "Average", "Good"], ["School", "UG", "PG"]],
                    handle_unknown="use_encoded_value", unknown_value=-1)
X_tr[["review", "education"]] = oe.fit_transform(X_tr[["review", "education"]])
```

## Label encoding (for the target only)

`LabelEncoder` maps **target classes** to 0…k−1. It's meant for `y`, not features.

```python
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
y_tr = le.fit_transform(y_tr)          # "No"→0, "Yes"→1
le.inverse_transform([1, 0])           # back to labels
```

Don't ordinal-encode nominal features for linear models: encoding Delhi=0, Mumbai=1, Pune=2 implies Pune − Mumbai = Mumbai − Delhi, which is meaningless. (Tree models tolerate it better.)

KEY: Ordinal data → OrdinalEncoder with an explicit category order.
KEY: LabelEncoder is for the target y.
KEY: Nominal features need one-hot encoding (next stop).

@page v=27 viz=encode title="One-hot encoding" vp={"mode":"ohe"}
cap: Each colour becomes its own 0/1 column; exactly one cube in every row is lit.
---
**One-hot encoding (OHE)** turns a nominal column with $k$ categories into $k$ binary columns — 1 where the row has that category, 0 elsewhere. No false order is introduced.

## The dummy-variable trap

The $k$ columns always sum to 1, so any one is predictable from the others — perfect **multicollinearity**, which breaks plain linear regression's maths. Drop one column ($k-1$ columns): `drop="first"`. Regularised models and trees don't need this.

## Too many categories

A "city" column with 500 values creates 500 sparse columns. Group rare categories into "Other" — scikit-learn does it with `min_frequency` or `max_categories`.

```python
from sklearn.preprocessing import OneHotEncoder
ohe = OneHotEncoder(drop="first", sparse_output=False,
                    handle_unknown="infrequent_if_exist", min_frequency=20)
ohe.set_output(transform="pandas")
X_tr_ohe = ohe.fit_transform(X_tr[["fuel", "owner"]])
X_te_ohe = ohe.transform(X_te[["fuel", "owner"]])
ohe.get_feature_names_out()
```

`pd.get_dummies(df, columns=["fuel"], drop_first=True)` is quick for EDA, but it **doesn't remember categories** — in production use `OneHotEncoder`, which handles unseen categories at prediction time.

NEW: For very high-cardinality columns, scikit-learn's **TargetEncoder** (since 1.3) replaces each category with a cross-fitted mean of the target — one column instead of hundreds, without leaking the label.

KEY: OHE makes k binary columns; drop one for linear models.
KEY: Use `handle_unknown` and `min_frequency` for robust production encoding.
KEY: Prefer OneHotEncoder over get_dummies in pipelines.

@page v=28 viz=flow title="ColumnTransformer" vp={"mode":"ct"}
cap: One DataFrame splits into three lanes — impute numbers, one-hot nominal columns, ordinal-encode ordered ones — then the results are concatenated.
---
Real datasets need **different transformations for different columns**. Doing them one by one and stitching arrays together is error-prone. `ColumnTransformer` applies each transformer to its own columns and concatenates the outputs.

```python
from sklearn.compose import ColumnTransformer, make_column_selector as sel
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

ct = ColumnTransformer(
    transformers=[
        ("num", SimpleImputer(strategy="median"), ["fever"]),
        ("ord", OrdinalEncoder(categories=[["Mild", "Strong"]]), ["cough"]),
        ("nom", OneHotEncoder(drop="first", sparse_output=False), ["gender", "city"]),
    ],
    remainder="passthrough",          # keep other columns (e.g. age) untouched
    verbose_feature_names_out=False,
).set_output(transform="pandas")

X_tr_t = ct.fit_transform(X_tr)
X_te_t = ct.transform(X_te)
```

You can also pick columns by type: `("num", StandardScaler(), sel(dtype_include="number"))`.

`remainder="drop"` (the default) silently discards unlisted columns — a common source of confusion.

KEY: ColumnTransformer = different preprocessing per column group, in one object.
KEY: Set `remainder` deliberately; use `set_output("pandas")` to keep column names.

@page v=29 viz=flow title="Machine learning pipelines A–Z" vp={"mode":"pipe"}
cap: Packets flow through every step of the pipeline in order — the same path in training and prediction.
---
A **Pipeline** chains preprocessing steps and a final model into one estimator. Calling `fit` runs `fit_transform` on each step and `fit` on the model; calling `predict` runs `transform` on each step and `predict` on the model.

## Why pipelines

- **No leakage** — every transformer learns only from training data, even inside cross-validation.
- **One object to deploy** — pickle it; the web app calls `pipe.predict(raw_df)`.
- **Tuning everything together** — grid-search preprocessing choices and model hyperparameters at once.

```python
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import cross_val_score, GridSearchCV
import joblib

pre = ColumnTransformer([
    ("age", SimpleImputer(), ["Age"]),
    ("emb", SimpleImputer(strategy="most_frequent"), ["Embarked"]),
], remainder="passthrough")

pipe = Pipeline([
    ("impute", pre),
    ("ohe", ColumnTransformer([("o", OneHotEncoder(sparse_output=False, handle_unknown="ignore"), [1, 3])], remainder="passthrough")),
    ("scale", MinMaxScaler()),
    ("select", SelectKBest(score_func=chi2, k=8)),
    ("model", DecisionTreeClassifier()),
])
print(cross_val_score(pipe, X_tr, y_tr, cv=5, scoring="accuracy").mean())

grid = GridSearchCV(pipe, {"model__max_depth": [1, 2, 3, 4, 5, None]}, cv=5).fit(X_tr, y_tr)
joblib.dump(grid.best_estimator_, "pipe.joblib")
```

Step parameters are addressed as `stepname__param`. `make_pipeline(...)` builds one with automatic names.

NEW: In scikit-learn 1.9, estimators' HTML display (just evaluate `pipe` in a notebook) shows each step, its output feature names and a fitted-attributes table — a quick way to debug pipelines.

KEY: Pipelines chain preprocessing + model and prevent leakage.
KEY: Tune any step with `step__param` in GridSearchCV.
KEY: Save and load the whole pipeline with joblib.

@page v=30 viz=transform title="Function transformer: log, reciprocal, square-root" vp={"mode":"log"}
cap: A right-skewed histogram becomes roughly bell-shaped after a log transform.
---
Many models — linear and logistic regression in particular — work best when features are roughly **normally distributed**. Mathematical transforms reshape skewed data.

| Transform | Formula | Use for |
|---|---|---|
| Log | $\log(1+x)$ | Right-skewed, positive data (income, fares) |
| Reciprocal | $1/x$ | Strong right skew; reverses order |
| Square / power | $x^2$ | Left-skewed data |
| Square root | $\sqrt{x}$ | Moderate right skew, counts |

## How to check normality

- Histogram / KDE plot.
- **Q-Q plot**: points on the diagonal line mean the data matches a normal distribution: `scipy.stats.probplot(x, dist="norm", plot=plt)`.
- `skew()` close to 0.

```python
import numpy as np
from sklearn.preprocessing import FunctionTransformer
from sklearn.compose import ColumnTransformer

log_tf = FunctionTransformer(np.log1p, inverse_func=np.expm1, feature_names_out="one-to-one")
ct = ColumnTransformer([("log", log_tf, ["Fare"])], remainder="passthrough")
```

`np.log1p` handles zeros safely; plain `np.log(0)` is −∞. `FunctionTransformer` wraps **any** function — including your own feature-construction code — so it can live inside a pipeline.

KEY: Log/sqrt fix right skew; squares fix left skew.
KEY: Check with histograms, Q-Q plots and skew.
KEY: FunctionTransformer puts any function inside a pipeline.

@page v=31 viz=transform title="Power transformer: Box-Cox and Yeo-Johnson" vp={"mode":"boxcox"}
cap: A power transform with a learned λ reshapes the skewed histogram into a near-normal one.
---
Instead of guessing which transform to use, **power transforms** search for the best exponent $\lambda$ (by maximum likelihood) to make each feature as Gaussian as possible.

## Box-Cox (strictly positive data)

$$x^{(\lambda)} = \begin{cases} \dfrac{x^{\lambda}-1}{\lambda} & \lambda \ne 0 \\[4pt] \ln x & \lambda = 0 \end{cases}$$

## Yeo-Johnson (any sign)

An extension that works with zeros and negative values; for $x \ge 0$:

$$x^{(\lambda)} = \begin{cases} \dfrac{(x+1)^{\lambda}-1}{\lambda} & \lambda \ne 0 \\[4pt] \ln(x+1) & \lambda = 0 \end{cases}$$

(with a mirrored formula for negative $x$).

```python
from sklearn.preprocessing import PowerTransformer
pt = PowerTransformer(method="box-cox", standardize=True)     # needs x > 0
X_tr_t = pt.fit_transform(X_tr + 1e-6)
pd.DataFrame({"col": X_tr.columns, "lambda": pt.lambdas_})

pt2 = PowerTransformer(method="yeo-johnson")                   # default; any values
```

In the video's concrete-strength dataset, applying Yeo-Johnson before linear regression lifts R² noticeably — because the features become closer to linear relationships with the target.

`QuantileTransformer(output_distribution="normal")` is a non-parametric alternative that forces any distribution to normal (it can distort small datasets).

NEW: Since scikit-learn 1.9, the Yeo-Johnson `transform` uses SciPy's numerically more stable `scipy.stats.yeojohnson` internally — same API, fewer numerical issues on extreme values.

KEY: Power transforms learn the best λ per feature.
KEY: Box-Cox needs positive values; Yeo-Johnson handles any.
KEY: Big wins for linear models on skewed data.

@page v=32 viz=binning title="Binning and binarization" vp={"mode":"quantile"}
cap: Values drop into quantile bins — each bin gets roughly the same number of points.
---
**Discretization (binning)** turns a continuous variable into intervals. It can tame outliers (they fall in the edge bins), capture non-linear effects for linear models, and make features easier to explain ("age 20–30").

## Strategies

| Strategy | Bins | Good for |
|---|---|---|
| `uniform` | Equal width | Evenly spread data |
| `quantile` | Equal frequency (same count per bin) | Skewed data, outliers |
| `kmeans` | Clusters of values | Data with natural groups |

Custom bins with domain knowledge (`pd.cut(age, [0, 18, 60, 120])`) are often best.

```python
from sklearn.preprocessing import KBinsDiscretizer, Binarizer
kb = KBinsDiscretizer(n_bins=10, encode="ordinal", strategy="quantile")
X_tr[["age_bin", "fare_bin"]] = kb.fit_transform(X_tr[["Age", "Fare"]])
kb.bin_edges_

# binarization: one threshold → 0/1
Binarizer(threshold=0).fit_transform(X_tr[["SibSp"]])   # traveling with siblings?
```

`encode="onehot"` produces one column per bin. Binning throws information away, so test whether it actually helps your model.

**Binarization** is the special case of two bins: a threshold makes a 0/1 feature (e.g. "has any siblings", or pixel on/off in images).

KEY: Uniform, quantile and k-means binning; custom bins from domain knowledge.
KEY: Binarizer applies a single threshold.
KEY: Binning can help linear models capture non-linearity, at the cost of detail.

@page v=33 viz=encode title="Handling mixed variables" vp={"mode":"split"}
cap: A mixed value like "A12" splits into a letter part and a number part, each its own feature.
---
Some columns mix types:

1. **Mixed within a value** — cabin "C85", ticket "A/5 21171": a letter prefix and a number.
2. **Mixed across rows** — a column that is sometimes a number, sometimes a category: "1", "2", "A", "3".

## Split into separate features

```python
# within a value: Cabin "C85" → deck "C", number 85
df["cabin_num"] = df["Cabin"].str.extract(r"(\d+)").astype("Float64")
df["cabin_cat"] = df["Cabin"].str[0]

# across rows: "number" column has numbers OR letters
df["number_numerical"] = pd.to_numeric(df["number"], errors="coerce")
df["number_categorical"] = df["number"].where(df["number_numerical"].isna())
```

Each new column now has a single type and can be imputed, scaled or encoded normally. The original column is dropped. Rows where a part is absent become missing values — which the next line handles.

KEY: Split mixed columns into a numeric part and a categorical part.
KEY: `pd.to_numeric(errors="coerce")` and `.str.extract` are the workhorses.

@page v=34 viz=encode title="Handling date and time variables" vp={"mode":"date"}
cap: A date string expands into month, weekday and weekend features.
---
Dates and times arrive as strings. A model can't use "2026-08-15" directly — but it can use the parts and differences.

```python
df["date"] = pd.to_datetime(df["order_date"], format="%Y-%m-%d")
df["year"] = df["date"].dt.year
df["month"] = df["date"].dt.month
df["quarter"] = df["date"].dt.quarter
df["dayofweek"] = df["date"].dt.dayofweek             # Monday = 0
df["is_weekend"] = df["dayofweek"].isin([5, 6]).astype(int)
df["week"] = df["date"].dt.isocalendar().week
df["days_since"] = (pd.Timestamp("2026-12-06") - df["date"]).dt.days

df["time"] = pd.to_datetime(df["msg_time"])
df["hour"] = df["time"].dt.hour
df["minute"] = df["time"].dt.minute
```

## Ideas that often help

- **Elapsed time** between two dates (delivery − order).
- **Cyclical encoding** for hour or month so 23:00 is close to 00:00: $\sin(2\pi\,h/24)$ and $\cos(2\pi\,h/24)$.
- **Flags**: holidays, month-end, payday.

NEW: pandas 3.0 changes the default datetime resolution it infers. If you compare or subtract datetimes from different sources, check `.dtype` (e.g. `datetime64[us]` vs `[ns]`) and convert with `.astype` when needed.

KEY: `pd.to_datetime` then `.dt` accessors extract year, month, weekday, hour.
KEY: Differences and cyclical sin/cos encodings are powerful features.
