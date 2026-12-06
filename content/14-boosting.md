@chapter id=boost n=14 color=#ffb400 fg=#101418 title="Boosting & Stacking" short="Boosting" viz=boost
cap: Each boosting stage fits a small tree to the remaining errors; the prediction (amber) improves stage by stage.
---
Boosting trains models **one after another**, each correcting the errors of the ensemble so far. It turns weak learners into a strong one and cuts **bias**. This line covers AdaBoost, gradient boosting (regression and classification, with the maths), XGBoost — the competition-winning implementation — and finally stacking and blending.

@page v=115 viz=adaboost title="How AdaBoost works: geometric intuition"
cap: After each round, misclassified points grow (more weight) so the next stump focuses on them.
---
**AdaBoost** (Adaptive Boosting) combines many **weak learners** — usually decision stumps (depth-1 trees, one split) — that are only slightly better than random.

## The loop

1. Give every training point an equal weight.
2. Train a stump on the weighted data.
3. Compute its weighted error and its **say** (amount of influence) — accurate stumps get a big say.
4. **Increase the weights of misclassified points**, decrease the others.
5. Repeat: the next stump concentrates on the points the ensemble still gets wrong.

The final model is a **weighted vote** of all stumps:

$$H(x) = \operatorname{sign}\Big(\sum_{m=1}^{M} \alpha_m\, h_m(x)\Big)$$

Geometrically, each stump is one axis-parallel cut; summing many weighted cuts builds a complex boundary from simple pieces.

Because it chases hard points, AdaBoost is **sensitive to noisy labels and outliers**.

KEY: AdaBoost trains stumps sequentially on re-weighted data.
KEY: Misclassified points gain weight; each stump gets a say α.

@page v=116 viz=adaboost title="AdaBoost step by step"
cap: Three rounds: stump error, its α, and the new point weights.
---
With labels $y_i \in \{-1,+1\}$ and $n$ rows:

1. **Initialise** weights $w_i = 1/n$.
2. For $m = 1..M$:
   - Fit stump $h_m$ minimising the weighted error.
   - **Error**: $\varepsilon_m = \sum_i w_i\,[h_m(x_i) \ne y_i]$.
   - **Say**: $\alpha_m = \dfrac12 \ln\dfrac{1-\varepsilon_m}{\varepsilon_m}$. Error 0.5 (random) gives α = 0; small error gives large α; error above 0.5 gives negative α (flip it).
   - **Update weights**: $w_i \leftarrow w_i\, e^{-\alpha_m y_i h_m(x_i)}$ — multiply by $e^{\alpha}$ if wrong, $e^{-\alpha}$ if right.
   - **Normalise** so weights sum to 1.
3. **Predict** $H(x) = \operatorname{sign}\big(\sum_m \alpha_m h_m(x)\big)$.

## Weights vs resampling

Learners that accept `sample_weight` use the weights directly. The video's version **resamples** the dataset in proportion to the weights (rows with high weight appear many times), which works with any learner.

## Worked numbers

Five points, one misclassified: $\varepsilon = 0.2$, $\alpha = \frac12\ln 4 \approx 0.69$. The wrong point's weight becomes $0.2 \times e^{0.69} = 0.4$; each right one $0.2 \times e^{-0.69} = 0.1$. Normalising (total 0.8): wrong → 0.5, right → 0.125 each. The mistake now carries half the total weight.

KEY: α = ½ ln((1 − ε)/ε).
KEY: Wrong points × e^α, right points × e^−α, then normalise.

@page v=117 viz=adaboost title="AdaBoost from scratch"
cap: The same algorithm, implemented with weighted stumps.
---
```python
import numpy as np
from sklearn.tree import DecisionTreeClassifier

class MyAdaBoost:
    def __init__(self, n_estimators=50):
        self.M = n_estimators
    def fit(self, X, y):                         # y in {-1, +1}
        n = len(y); w = np.full(n, 1 / n)
        self.stumps, self.alphas = [], []
        for _ in range(self.M):
            stump = DecisionTreeClassifier(max_depth=1).fit(X, y, sample_weight=w)
            pred = stump.predict(X)
            err = np.clip(w[pred != y].sum(), 1e-10, 1 - 1e-10)
            alpha = 0.5 * np.log((1 - err) / err)
            w = w * np.exp(-alpha * y * pred)
            w /= w.sum()
            self.stumps.append(stump); self.alphas.append(alpha)
        return self
    def predict(self, X):
        agg = sum(a * s.predict(X) for a, s in zip(self.alphas, self.stumps))
        return np.sign(agg)

y_pm = np.where(y_tr == 1, 1, -1)
model = MyAdaBoost(100).fit(X_tr, y_pm)
(model.predict(X_te) == np.where(y_te == 1, 1, -1)).mean()
```

Plotting the decision boundary after 1, 5, 20 and 100 stumps shows it growing from a single straight cut into a detailed staircase.

KEY: About 20 lines implement AdaBoost with weighted stumps.
KEY: Prediction is the sign of the α-weighted vote.

@page v=118 viz=search title="AdaBoost hyperparameters and GridSearchCV" vp={"mode":"grid"}
cap: Searching n_estimators × learning_rate for the best cross-validated score.
---
| Hyperparameter | Effect |
|---|---|
| `estimator` | The weak learner; default is a depth-1 tree. Depth 2–3 can help on complex data. |
| `n_estimators` | Number of boosting rounds. Too many can overfit noisy data. |
| `learning_rate` | Shrinks each learner's contribution (multiplies α). Smaller rates need more estimators but generalise better. |

`n_estimators` and `learning_rate` trade off: halve the rate, roughly double the estimators.

```python
from sklearn.ensemble import AdaBoostClassifier
from sklearn.model_selection import GridSearchCV
ada = AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=1), random_state=0)
grid = GridSearchCV(ada, {
    "n_estimators": [50, 100, 300, 500],
    "learning_rate": [0.01, 0.1, 0.5, 1.0],
    "estimator__max_depth": [1, 2, 3],
}, cv=5, n_jobs=-1).fit(X_tr, y_tr)
grid.best_params_, grid.best_score_
```

NEW: Current scikit-learn's AdaBoostClassifier uses the SAMME algorithm; the older SAMME.R option has been removed and the `algorithm` parameter is deprecated, so leave it unset. Use `estimator=` (not `base_estimator=`).

KEY: Tune n_estimators, learning_rate and the weak learner's depth together.
KEY: Lower learning rate + more estimators usually generalises better.

@page v=119 viz=flow title="Bagging vs boosting" vp={"mode":"boosting"}
cap: Boosting is a chain: each weak learner is trained after, and because of, the one before.
---
| | Bagging | Boosting |
|---|---|---|
| Training | **Parallel**, independent | **Sequential**, each depends on the previous |
| Base learners | Strong, low-bias, high-variance (deep trees) | Weak, high-bias, low-variance (stumps, shallow trees) |
| Data per learner | Bootstrap samples | Re-weighted data or residuals |
| Combination | Equal vote / mean | Weighted by learner quality |
| Reduces | **Variance** | **Bias** (and some variance) |
| Overfitting risk | Low | Higher — needs learning rate, early stopping |
| Sensitivity to noise | Robust | Can chase outliers |
| Examples | Bagging, Random Forest, Extra Trees | AdaBoost, Gradient Boosting, XGBoost, LightGBM, CatBoost |

Rule of thumb: if a single deep tree overfits, bag it. If a simple model underfits, boost it. On most tabular problems a well-tuned gradient boosting model edges out a random forest, but the forest is easier to get right first time.

KEY: Bagging: parallel, deep trees, cuts variance.
KEY: Boosting: sequential, weak learners, cuts bias.

@page v=120 viz=boost title="Gradient boosting explained (regression)"
cap: Start from the mean (stage 0); each stage adds a small tree fitted to the residuals (red), shrinking them.
---
**Gradient boosting** builds an additive model stage by stage, where each new tree fits the **residual errors** of the current ensemble.

## For regression with squared error

1. Start with a constant: $F_0(x) = \bar y$.
2. Compute residuals: $r_i = y_i - F_{m-1}(x_i)$.
3. Fit a small regression tree $h_m$ to the residuals.
4. Update with a **learning rate** $\nu$: $F_m(x) = F_{m-1}(x) + \nu\, h_m(x)$.
5. Repeat for $M$ stages.

Each tree learns "what's still missing". The learning rate (shrinkage, 0.01–0.3) makes each step small, which reduces overfitting; small rates need more trees.

```python
from sklearn.ensemble import GradientBoostingRegressor
gbr = GradientBoostingRegressor(n_estimators=500, learning_rate=0.05, max_depth=3,
                                subsample=0.8, random_state=0).fit(X_tr, y_tr)
```

Key hyperparameters: `n_estimators`, `learning_rate`, `max_depth` (2–5; trees stay shallow), `subsample` < 1 (stochastic gradient boosting — adds randomness, reduces variance), `min_samples_leaf`. Use `n_iter_no_change` with `validation_fraction` for **early stopping**.

KEY: Each tree fits the residuals of the current model.
KEY: Shrink each step with a learning rate; use early stopping.

@page v=121 viz=boost title="Gradient boosting: the mathematics"
cap: Each stage is one step of gradient descent in function space.
---
Why "gradient"? Gradient boosting is **gradient descent in function space**.

For any differentiable loss $L(y, F(x))$:

1. Initialise with the best constant: $F_0 = \arg\min_\gamma \sum_i L(y_i, \gamma)$.
2. For $m = 1..M$:
   - Compute **pseudo-residuals** — the negative gradient of the loss with respect to the current prediction:
   $$r_{im} = -\left[\frac{\partial L(y_i, F(x_i))}{\partial F(x_i)}\right]_{F = F_{m-1}}$$
   - Fit a regression tree to the $r_{im}$, giving leaf regions $R_{jm}$.
   - For each leaf, find the best output value: $\gamma_{jm} = \arg\min_\gamma \sum_{x_i\in R_{jm}} L(y_i, F_{m-1}(x_i) + \gamma)$.
   - Update: $F_m(x) = F_{m-1}(x) + \nu \sum_j \gamma_{jm}\,[x \in R_{jm}]$.

## Squared error recovers the simple version

With $L = \tfrac12 (y - F)^2$: $\partial L/\partial F = -(y-F)$, so the pseudo-residual is just $y - F$ — the ordinary residual — and each leaf's best value is the mean residual in it.

Different losses give different algorithms from the same recipe: absolute error (robust; residual signs), Huber, quantile (prediction intervals), log loss (classification, next stop).

KEY: Pseudo-residuals = negative gradient of the loss.
KEY: Squared error → ordinary residuals; other losses plug into the same recipe.

@page v=122 viz=boost title="Gradient boosting for classification" vp={"mode":"class"}
cap: For classification the model works in log-odds; stage by stage the predicted probabilities move towards the 0/1 labels.
---
For binary classification, the model predicts **log-odds** $F(x)$, converted to a probability with the sigmoid: $p = \sigma(F)$. The loss is log loss.

## Steps

1. **Initial prediction**: the log-odds of the positive class, $F_0 = \ln\frac{\#\text{pos}}{\#\text{neg}}$.
2. **Pseudo-residuals**: for log loss, $r_i = y_i - p_i$ — the gap between the label (0/1) and the current probability.
3. **Fit a regression tree** to these residuals.
4. **Leaf outputs** (one Newton step):
$$\gamma_j = \frac{\sum_{i\in R_j} r_i}{\sum_{i \in R_j} p_i(1-p_i)}$$
5. **Update** log-odds: $F_m = F_{m-1} + \nu\,\gamma_{j(x)}$, recompute $p = \sigma(F_m)$, repeat.

Geometrically, each stage nudges the decision boundary to fix the points it currently misclassifies most confidently.

```python
from sklearn.ensemble import GradientBoostingClassifier, HistGradientBoostingClassifier
gbc = GradientBoostingClassifier(n_estimators=300, learning_rate=0.05, max_depth=3).fit(X_tr, y_tr)

# much faster on large data; native missing values and categorical support
hgb = HistGradientBoostingClassifier(max_iter=500, learning_rate=0.05,
                                     early_stopping=True, categorical_features="from_dtype").fit(X_tr, y_tr)
```

For $K$ classes, one tree per class per stage is fit to the softmax residuals.

KEY: Classification boosting works in log-odds with residuals y − p.
KEY: Leaf values come from a Newton step: Σr / Σp(1 − p).
KEY: HistGradientBoosting is scikit-learn's fast modern implementation.

@page v=123 viz=boost title="Introduction to XGBoost" vp={"mode":"xgb"}
cap: XGBoost follows the same residual-fitting path, with regularised trees and second-order maths.
---
**XGBoost** (eXtreme Gradient Boosting, Tianqi Chen, 2014) is an optimised, regularised implementation of gradient boosting that dominated Kaggle competitions and is still a default choice for tabular data.

## What makes it "extreme"

**Performance**
- Second-order (Newton) optimisation using gradients **and** hessians.
- **Regularised objective**: penalties on the number of leaves (γ) and leaf weights (λ, α).
- **Sparsity-aware**: learns a default direction for missing values at every split.
- Native categorical feature support.

**Speed**
- Histogram-based split finding (`tree_method="hist"`, the default).
- Parallel split search across features; cache-aware memory layout; out-of-core training; GPU support.

**Flexibility**
- Regression, classification, ranking, survival, custom objectives; Python, R, Java, Spark, Dask.
- Built-in cross-validation and early stopping.

```python
# pip install xgboost
from xgboost import XGBClassifier
xgb = XGBClassifier(n_estimators=1000, learning_rate=0.05, max_depth=6,
                    subsample=0.8, colsample_bytree=0.8,
                    early_stopping_rounds=50, eval_metric="logloss")
xgb.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=100)
xgb.best_iteration
```

NEW: XGBoost 3.x (current: 3.4, August 2026) uses `device="cuda"` for GPUs, takes `early_stopping_rounds` in the constructor, and since 3.3 **enables categorical feature support by default** for DataFrame columns with a category dtype. It also added expectile regression in 3.3.

KEY: XGBoost = gradient boosting + regularisation + second-order maths + engineering.
KEY: Use early stopping on a validation set.

@page v=124 viz=boost title="XGBoost for regression" vp={"mode":"xgb"}
cap: Stage by stage the regularised trees pull the prediction towards the data.
---
For squared error, the gradient of each row is $g_i = \hat y_i - y_i$ and the hessian $h_i = 1$.

## Building one tree

1. **Start** with an initial prediction (0.5 by default, or the mean via `base_score`).
2. **Residuals**: $r_i = y_i - \hat y_i$.
3. **Similarity score** of a node:
$$\text{Similarity} = \frac{\big(\sum_i r_i\big)^2}{n_{node} + \lambda}$$
Residuals of opposite signs cancel → low similarity; same signs → high similarity. $\lambda$ shrinks it.
4. **Gain** of a split:
$$\text{Gain} = \text{Sim}_{L} + \text{Sim}_{R} - \text{Sim}_{root}$$
Try every threshold; pick the highest gain.
5. **Prune**: remove a split if $\text{Gain} - \gamma < 0$.
6. **Leaf output**: $\displaystyle w = \frac{\sum_i r_i}{n_{leaf} + \lambda}$.
7. **Update**: $\hat y \leftarrow \hat y + \eta\,w$; repeat with the new residuals.

## Effects of λ

Larger λ lowers similarity scores (more pruning) and shrinks leaf outputs — more conservative trees, especially for leaves with few rows.

```python
from xgboost import XGBRegressor
reg = XGBRegressor(n_estimators=500, learning_rate=0.05, max_depth=4,
                   reg_lambda=1.0, gamma=0.0, min_child_weight=1).fit(X_tr, y_tr)
```

KEY: Similarity = (Σr)² / (n + λ); Gain = left + right − root.
KEY: γ prunes weak splits; λ shrinks scores and leaf values.

@page v=125 viz=boost title="XGBoost for classification" vp={"mode":"class"}
cap: Log-odds updates move each point's probability towards its label.
---
For log loss, with $p_i$ the current probability: gradient $g_i = p_i - y_i$, hessian $h_i = p_i(1-p_i)$.

## The changed formulas

$$\text{Similarity} = \frac{\big(\sum_i r_i\big)^2}{\sum_i p_i(1-p_i) + \lambda}, \qquad w = \frac{\sum_i r_i}{\sum_i p_i(1-p_i) + \lambda}$$

with $r_i = y_i - p_i$. The denominator now uses the hessian (the "cover"), so the **min_child_weight** parameter — the minimum total hessian in a leaf — matters: leaves where all probabilities are near 0 or 1 have tiny cover and can be blocked.

## Steps

1. Initial probability 0.5 → log-odds 0.
2. Compute residuals, grow the tree with similarity and gain, prune with γ.
3. Leaf outputs are in **log-odds**; add $\eta\,w$ to each row's log-odds.
4. Convert back with the sigmoid; repeat.

```python
from xgboost import XGBClassifier
clf = XGBClassifier(n_estimators=400, learning_rate=0.1, max_depth=4,
                    min_child_weight=1, reg_lambda=1, scale_pos_weight=1,
                    eval_metric="auc").fit(X_tr, y_tr)
clf.predict_proba(X_te)[:5]
```

For imbalanced data set `scale_pos_weight = #negatives / #positives`. Multi-class uses `objective="multi:softprob"` automatically.

KEY: Classification uses the hessian p(1 − p) in similarity and leaf values.
KEY: Outputs are log-odds, converted with the sigmoid.

@page v=126 viz=boost title="The mathematics behind XGBoost" vp={"mode":"xgb"}
cap: Each tree minimises a second-order approximation of the regularised loss.
---
## The objective

At stage $t$, add a tree $f_t$ to minimise

$$\mathcal{L}^{(t)} = \sum_i L\big(y_i,\, \hat y_i^{(t-1)} + f_t(x_i)\big) + \Omega(f_t), \qquad \Omega(f) = \gamma T + \tfrac12 \lambda \sum_{j=1}^{T} w_j^2$$

where $T$ is the number of leaves and $w_j$ the leaf weights.

## Second-order Taylor expansion

$$\mathcal{L}^{(t)} \approx \sum_i \Big[g_i f_t(x_i) + \tfrac12 h_i f_t(x_i)^2\Big] + \gamma T + \tfrac12\lambda\sum_j w_j^2$$

with $g_i = \partial_{\hat y} L$ and $h_i = \partial^2_{\hat y} L$ at the previous prediction (constants dropped).

## Optimal leaf weights

Group rows by leaf, $G_j = \sum_{i\in j} g_i$, $H_j = \sum_{i \in j} h_i$:

$$\mathcal{L} = \sum_j \Big[G_j w_j + \tfrac12 (H_j + \lambda) w_j^2\Big] + \gamma T \;\Rightarrow\; w_j^* = -\frac{G_j}{H_j + \lambda}$$

$$\mathcal{L}^* = -\frac12 \sum_j \frac{G_j^2}{H_j + \lambda} + \gamma T$$

## Split gain

$$\text{Gain} = \frac12\Big[\frac{G_L^2}{H_L+\lambda} + \frac{G_R^2}{H_R+\lambda} - \frac{(G_L+G_R)^2}{H_L+H_R+\lambda}\Big] - \gamma$$

For squared error ($g = \hat y - y$, $h = 1$), $G^2/(H+\lambda)$ is exactly the "similarity score" of stop 124 — the intuition and the maths match. Any loss with a gradient and hessian plugs in.

KEY: XGBoost minimises a 2nd-order Taylor approximation of a regularised loss.
KEY: w* = −G/(H + λ); gain compares G²/(H + λ) before and after a split.

@page v=127 viz=flow title="Stacking and blending" vp={"mode":"stacking"}
cap: Base models produce out-of-fold predictions; a meta-model learns how to combine them.
---
Voting combines models with fixed rules. **Stacking** learns the combination: a **meta-model** is trained on the base models' predictions.

## Stacking (with K-fold)

1. Split training data into K folds.
2. For each base model, train on K−1 folds and predict the held-out fold → **out-of-fold predictions** for every training row.
3. Train the meta-model on these predictions (as features) and the true labels.
4. Refit each base model on all training data for use at prediction time.

Out-of-fold predictions are essential: if base models predicted their own training rows, the meta-model would learn from overconfident, leaky inputs.

## Blending

A simpler variant: hold out one validation split; base models train on the rest and predict the hold-out; the meta-model trains on those hold-out predictions. Faster, but uses less data.

```python
from sklearn.ensemble import StackingClassifier, RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression

stack = StackingClassifier(
    estimators=[("knn", make_pipeline(StandardScaler(), KNeighborsClassifier())),
                ("rf", RandomForestClassifier(n_estimators=300)),
                ("svc", make_pipeline(StandardScaler(), SVC(probability=True)))],
    final_estimator=LogisticRegression(),
    cv=5, stack_method="predict_proba", passthrough=False, n_jobs=-1,
).fit(X_tr, y_tr)
```

Use a simple meta-model (logistic/linear regression) to avoid overfitting; `passthrough=True` also gives it the original features. Multi-layer stacking is possible but rarely worth the complexity outside competitions.

KEY: Stacking trains a meta-model on out-of-fold base predictions.
KEY: Blending uses one hold-out split instead of K folds.
