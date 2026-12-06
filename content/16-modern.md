@chapter id=modern n=16 color=#00a05a title="2026 Updates: What Changed Since the Videos" short="2026 updates" viz=cycle vp={"mode":"tools","center":"2026 toolkit"}
cap: The current toolkit: environments, notebooks, pandas 3 and scikit-learn 1.9.
---
The playlist was recorded from 2021 onwards. The ideas haven't changed — but libraries have moved, and a few practices have become standard. This line collects the most useful updates and fills the gaps between the videos: cross-validation and leakage, modern boosting libraries, explainability, calibration, deployment, and where to go next.

**Version cheat-sheet (late 2026)**

| Library | Current | What changed for this course |
|---|---|---|
| scikit-learn | 1.9 | `set_output(transform="pandas")`; `sparse_output` in OneHotEncoder; LogisticRegression `penalty` deprecated → `l1_ratio`; `root_mean_squared_error`; TargetEncoder; TunedThresholdClassifierCV; experimental callbacks |
| pandas | 3.0 | default `str` dtype; copy-on-write always on; `SettingWithCopyWarning` gone |
| XGBoost | 3.4 | `device="cuda"`; categorical support on by default (3.3+); early stopping in the constructor |
| Optuna | 5.1 | new TPE defaults, GPSampler stable, constraints in the core API |
| Profiling | ydata-profiling | renamed from pandas-profiling |

@extra viz=flow title="Cross-validation and data leakage" vp={"mode":"cv"}
cap: Five folds take turns as validation; their mean score guides choices, and the test set is touched only once at the end.
---
The videos use cross-validation throughout; here it is in one place.

## K-fold cross-validation

Split the training data into $k$ folds; train on $k-1$, validate on the remaining one; rotate; average the scores. The mean estimates generalisation, the standard deviation its stability.

```python
from sklearn.model_selection import cross_validate, StratifiedKFold, TimeSeriesSplit, GroupKFold
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
res = cross_validate(pipe, X_tr, y_tr, cv=cv, scoring=["accuracy", "f1_macro"], return_train_score=True)
```

| Data | Splitter |
|---|---|
| Classification | `StratifiedKFold` keeps class ratios |
| Several rows per user/patient | `GroupKFold` — the same group never in train and validation |
| Time series | `TimeSeriesSplit` — always train on the past, validate on the future |

## Data leakage: the silent killer

Leakage = information from outside the training data (or from the future) sneaks into training, so validation scores look great and production fails.

- **Preprocessing leakage**: scaling, imputing, SMOTE or feature selection fitted on all data before splitting. Fix: put everything inside a `Pipeline`.
- **Target leakage**: a feature only known after the outcome ("refund issued" when predicting fraud).
- **Temporal leakage**: random splits on time-ordered data.
- **Duplicate leakage**: the same entity in train and test.

A suspicious feature with enormous importance, or a near-perfect score, usually means leakage.

KEY: Use the splitter that matches your data's structure.
KEY: Every data-dependent step goes inside the pipeline.

@extra viz=boost title="Modern gradient boosting: HistGradientBoosting, LightGBM, CatBoost"
cap: All modern boosters share this residual-fitting core; they differ in speed tricks and categorical handling.
---
XGBoost has company. All three below are gradient-boosted trees with histogram-based splits — fast on millions of rows.

| Library | Distinctive features | When to reach for it |
|---|---|---|
| **HistGradientBoosting** (scikit-learn) | Native missing values, native categorical features, early stopping on by default for big data; no extra install | First boosted model; pipelines |
| **LightGBM** (Microsoft) | Leaf-wise tree growth, GOSS sampling, very fast and memory-efficient | Large datasets, speed |
| **CatBoost** (Yandex) | Ordered boosting and ordered target statistics for categories; strong defaults | Many categorical columns, little tuning |
| **XGBoost** | Mature, regularised, GPU, broad ecosystem | Everything; competitions |

```python
from sklearn.ensemble import HistGradientBoostingClassifier
hgb = HistGradientBoostingClassifier(learning_rate=0.05, max_iter=1000, max_leaf_nodes=31,
                                     l2_regularization=1.0, categorical_features="from_dtype",
                                     early_stopping=True, random_state=0)

import lightgbm as lgb
lgbm = lgb.LGBMClassifier(n_estimators=2000, learning_rate=0.03, num_leaves=31, subsample=0.8, colsample_bytree=0.8)
lgbm.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], callbacks=[lgb.early_stopping(100)])

from catboost import CatBoostClassifier
cat = CatBoostClassifier(iterations=2000, learning_rate=0.05, depth=6, cat_features=cat_cols, verbose=200)
```

Tuning priority for any booster: learning rate + number of trees (with early stopping), then tree size (depth / leaves), then sampling (row/column subsample), then regularisation.

KEY: HistGradientBoosting is the built-in fast booster.
KEY: LightGBM for speed, CatBoost for categorical-heavy data.

@extra viz=importance title="Explaining models: permutation importance, PDP and SHAP" vp={"mode":"perm"}
cap: Permutation importance: how much the score drops when each feature is shuffled.
---
Stakeholders ask *why*. Three tools answer at different levels.

## Global: which features matter?

**Permutation importance** (stop 114) on held-out data — model-agnostic and honest.

## Global: how does a feature affect predictions?

**Partial dependence (PDP)** shows the average prediction as one feature varies; **ICE** curves show it per row.

```python
from sklearn.inspection import PartialDependenceDisplay
PartialDependenceDisplay.from_estimator(model, X_te, ["age", "fare"], kind="both")
```

## Local: why this prediction?

**SHAP** values split a single prediction into contributions from each feature, based on Shapley values from game theory: contributions add up exactly to (prediction − average prediction).

```python
# pip install shap
import shap
explainer = shap.Explainer(model, X_tr)        # TreeExplainer is chosen automatically for trees
sv = explainer(X_te)
shap.plots.waterfall(sv[0])                    # one prediction
shap.plots.beeswarm(sv)                        # global summary
```

Explanations describe the **model**, not causation in the world — and with correlated features, credit can be split in unintuitive ways.

KEY: Permutation importance (global), PDP/ICE (effect shape), SHAP (per prediction).
KEY: Explanations describe the model, not real-world causes.

@extra viz=roc title="Calibration and decision thresholds"
cap: Every point on the curve is a different threshold; the right one depends on the cost of each error.
---
Two questions the videos touch on but are worth making explicit.

## 1. Can I trust the probabilities?

A model is **calibrated** if, among cases it scores 0.8, about 80% are positive. Logistic regression is usually well calibrated; Naive Bayes, SVMs, random forests and boosted trees often aren't.

```python
from sklearn.calibration import CalibratedClassifierCV, CalibrationDisplay
cal = CalibratedClassifierCV(rf, method="isotonic", cv=5).fit(X_tr, y_tr)
CalibrationDisplay.from_estimator(cal, X_te, y_te, n_bins=10)
```

Methods: `sigmoid` (Platt), `isotonic` (needs more data) and — new in scikit-learn 1.8 — `temperature` scaling, a single-parameter method well suited to multi-class problems.

## 2. Where should the threshold be?

0.5 is arbitrary. Choose the threshold that optimises your real objective:

```python
from sklearn.model_selection import TunedThresholdClassifierCV
tuned = TunedThresholdClassifierCV(model, scoring="f1", cv=5).fit(X_tr, y_tr)
tuned.best_threshold_
```

Or put money on it: if a missed fraud costs ₹10,000 and a false alarm costs ₹200, pick the threshold that minimises expected cost on validation data.

KEY: Calibrate before using probabilities for decisions.
KEY: Tune the threshold to your metric or costs; 0.5 is just a default.

@extra viz=flow title="From notebook to production" vp={"mode":"deploy"}
cap: A saved pipeline becomes an API in a container, deployed, monitored, and retrained in a loop.
---
Stage 8–10 of the MLDLC (stop 9), concretely.

## 1. Save the whole pipeline

```python
import joblib
joblib.dump(best_pipeline, "model.joblib")        # preprocessing + model together
```

Pin library versions (`requirements.txt` or `uv.lock`) — a pickle saved with one scikit-learn version may not load with another. For cross-language serving, consider ONNX (`skl2onnx`).

## 2. Serve it

```python
# app.py  —  uvicorn app:app
from fastapi import FastAPI
import joblib, pandas as pd
app = FastAPI()
model = joblib.load("model.joblib")

@app.post("/predict")
def predict(rows: list[dict]):
    df = pd.DataFrame(rows)
    return {"proba": model.predict_proba(df)[:, 1].tolist()}
```

Streamlit or Gradio give you a demo UI in a few lines.

## 3. Package, deploy, track

Docker image → a cloud service (Render, Railway, AWS, GCP, Azure). Track experiments and register model versions with **MLflow** or Weights & Biases.

## 4. Monitor and retrain

Log inputs and predictions; watch for **data drift** (input distributions changing) and **concept drift** (the relationship changing). Alert, retrain on fresh data, compare against the current model, and promote only if it's better.

KEY: Ship the pipeline, not just the model; pin versions.
KEY: API + container + monitoring + retraining loop = MLOps.

@extra viz=hero title="Where to go next"
cap: You've covered the full classic-ML map. The next territory is deep learning.
---
You now know the whole classic machine-learning workflow: framing, data gathering, EDA, feature engineering, linear and logistic models, Naive Bayes, KNN, SVMs, trees, ensembles, boosting, clustering, imbalance and tuning.

## Consolidate with projects

1. **Regression**: house or car price prediction with a full pipeline, Ridge vs gradient boosting, deployed as an API.
2. **Classification**: churn or credit default with imbalanced data, threshold tuning and SHAP explanations.
3. **Clustering**: customer segmentation with K-Means and DBSCAN, profiled and visualised.
4. **Kaggle**: one competition end-to-end — read top notebooks afterwards.

## Deepen the maths

Linear algebra (vectors, matrices, eigen-decomposition), calculus (partial derivatives, chain rule), probability and statistics (distributions, hypothesis testing, maximum likelihood).

## Next playlists and topics

- **Deep learning**: perceptrons → multi-layer networks → backpropagation → CNNs (images) → RNNs/LSTMs → Transformers. CampusX's "100 Days of Deep Learning" continues directly from here, using PyTorch or Keras.
- **NLP and generative AI**: text preprocessing, embeddings, Transformers, large language models, retrieval-augmented generation.
- **Time series**: ARIMA, Prophet, boosted trees with lag features.
- **MLOps**: MLflow, Docker, CI/CD, monitoring.

Revisit this guide whenever a topic feels hazy — use the search box to jump straight to it.

KEY: Build three or four complete projects to consolidate.
KEY: Deep learning is the natural next line on the map.
