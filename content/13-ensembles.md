@chapter id=ens n=13 color=#e5007d title="Ensembles: Voting, Bagging & Random Forest" short="Bagging & forests" viz=forest
cap: A forest of trees, each voting; the majority becomes the prediction.
---
One model can be wrong in its own particular way; many different models are rarely wrong in the same way. **Ensemble learning** combines models to cut errors. This line covers voting, bagging and the random forest — the most reliable "first model to try" on tabular data — plus tuning, out-of-bag evaluation and feature importance.

@page v=101 viz=flow title="Introduction to ensemble learning" vp={"mode":"ensemble"}
cap: Data feeds several models; their outputs are combined into one prediction.
---
The **wisdom of the crowd**: averaging many independent, reasonably good guesses beats most individuals. If each of 25 classifiers is right 60% of the time and their errors are independent, a majority vote is right about 85% of the time.

The catch: errors must be **diverse**. Ten copies of the same model add nothing.

## Ways to get diversity

- **Different algorithms** on the same data → *voting*, *stacking*.
- **Same algorithm on different samples** of the data → *bagging*, *random forest*.
- **Same algorithm trained sequentially on the previous models' mistakes** → *boosting*.

## The four families

| Method | How models differ | Combine | Mainly reduces |
|---|---|---|---|
| Voting | different algorithms | vote / average | variance |
| Stacking | different algorithms | a meta-model learns how | bias and variance |
| Bagging / RF | bootstrap samples (+ random features) | vote / average | **variance** |
| Boosting | sequential, focus on errors | weighted sum | **bias** |

Ensembles win most tabular competitions. Costs: more compute, less interpretability.

KEY: Ensembles combine diverse models to reduce error.
KEY: Voting, stacking, bagging and boosting differ in how they create diversity.

@page v=102 viz=flow title="Voting ensemble: the core idea" vp={"mode":"voting"}
cap: Three different algorithms vote on every prediction.
---
A **voting ensemble** trains several *different* algorithms on the same data and combines their predictions.

## Why it works

Suppose three classifiers are each 70% accurate with independent errors. The majority is correct whenever at least two are correct:

$$P = 0.7^3 + 3\cdot 0.7^2 \cdot 0.3 = 0.343 + 0.441 = 0.784$$

78% from three 70% models. In practice errors are correlated, so gains are smaller — but still real if the models are diverse (say a linear model, a tree and an SVM, which make different kinds of mistakes).

## Conditions

1. Each base model should be better than random.
2. Base models should be as **different** as possible.

Voting helps most when base models have similar accuracy; a much stronger model can be dragged down by weaker ones — give it a larger weight.

KEY: Voting combines different algorithms trained on the same data.
KEY: Gains depend on accuracy and diversity of the base models.

@page v=103 viz=flow title="Voting classifier: hard vs soft voting" vp={"mode":"voting"}
cap: Each classifier's prediction flows to the vote node.
---
## Hard voting

Each model casts one vote for a class; the **majority** wins.

## Soft voting

Average the predicted **probabilities** and take the class with the highest mean:

$$\hat y = \arg\max_k \frac{1}{M}\sum_{m=1}^{M} w_m\, p_{m,k}(x)$$

Soft voting usually works better — a confident model counts for more than a hesitant one — but every model must output calibrated `predict_proba` (for SVC, set `probability=True`).

```python
from sklearn.ensemble import VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import cross_val_score

estimators = [("lr", make_pipeline(StandardScaler(), LogisticRegression())),
              ("svc", make_pipeline(StandardScaler(), SVC(probability=True))),
              ("dt", DecisionTreeClassifier(max_depth=4))]
for name, est in estimators:
    print(name, cross_val_score(est, X, y, cv=10).mean())

for voting in ["hard", "soft"]:
    vc = VotingClassifier(estimators, voting=voting, weights=[2, 1, 1])
    print(voting, cross_val_score(vc, X, y, cv=10).mean())
```

Ensembling several copies of the same algorithm with **different hyperparameters** (e.g. SVMs with different degrees) is also a valid voting ensemble.

KEY: Hard voting counts labels; soft voting averages probabilities.
KEY: Soft voting is usually better if probabilities are reliable.

@page v=104 viz=flow title="Voting regressor" vp={"mode":"voting"}
cap: Regression models' outputs are averaged instead of voted.
---
For regression, the ensemble prediction is the (optionally weighted) **average** of the base models' predictions:

$$\hat y = \frac{\sum_m w_m\, \hat y_m}{\sum_m w_m}$$

```python
from sklearn.ensemble import VotingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

vr = VotingRegressor([
    ("lr", LinearRegression()),
    ("svr", make_pipeline(StandardScaler(), SVR())),
    ("dt", DecisionTreeRegressor(max_depth=5)),
], weights=[1, 1, 2])
cross_val_score(vr, X, y, cv=10, scoring="r2").mean()
```

Try a few weight combinations (or a grid search over `weights`) — the best usually up-weights the strongest model without ignoring the others. Averaging different model types smooths their individual errors: a tree's steps and a linear model's straight line partly cancel.

KEY: Voting regressor = weighted average of different regressors.
KEY: Tune weights with cross-validation.

@page v=105 viz=bootstrap title="Bagging: introduction"
cap: Rows are drawn with replacement into three bags; some rows appear twice, others not at all.
---
**Bagging** (bootstrap aggregating) uses **one algorithm** but trains each copy on a different **bootstrap sample** — $n$ rows drawn *with replacement* from the $n$ training rows. Then it aggregates: majority vote for classification, mean for regression.

## Why bootstrap

Each sample contains about 63.2% of the distinct rows (the rest are duplicates):

$$1 - \Big(1-\frac1n\Big)^n \approx 1 - e^{-1} \approx 0.632$$

So each model sees a slightly different dataset and learns a slightly different function.

## Why it works

Bagging is a **variance reducer**. Averaging $M$ models each with variance $\sigma^2$ and pairwise correlation $\rho$ gives

$$\text{Var} = \rho\,\sigma^2 + \frac{1-\rho}{M}\sigma^2$$

The second term vanishes as $M$ grows. That's ideal for **low-bias, high-variance** learners — fully grown decision trees, KNN with small k. Bagging linear models helps little (they're already low variance).

## Variants

- **Pasting**: sampling *without* replacement.
- **Random subspaces**: sample features, not rows.
- **Random patches**: sample both.

KEY: Bagging = bootstrap samples + one algorithm + aggregate.
KEY: It reduces variance; best with unstable learners like deep trees.

@page v=106 viz=bootstrap title="Bagging classifiers"
cap: Each bag trains its own classifier; their votes are combined.
---
```python
from sklearn.ensemble import BaggingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC

bag = BaggingClassifier(
    estimator=DecisionTreeClassifier(),
    n_estimators=500,
    max_samples=0.5,          # each model sees 50% of rows
    bootstrap=True,           # with replacement (False = pasting)
    max_features=1.0,         # <1.0 → random subspaces
    bootstrap_features=False,
    oob_score=True,
    n_jobs=-1, random_state=42,
).fit(X_tr, y_tr)
bag.oob_score_, bag.score(X_te, y_te)

# bagging works with any estimator
bag_svc = BaggingClassifier(estimator=SVC(), n_estimators=50, max_samples=0.25).fit(X_tr, y_tr)
```

## Guidelines from experiments

- Bagging usually beats pasting slightly (more diversity).
- `max_samples` around 25–50% often works well and trains faster.
- More estimators never hurt accuracy — they just cost time; gains plateau.
- Random subspaces help with many features.

Tune `n_estimators`, `max_samples`, `max_features` and `bootstrap` with `GridSearchCV`.

NEW: Use `estimator=`; the old `base_estimator=` argument was removed in scikit-learn 1.4.

KEY: BaggingClassifier wraps any estimator.
KEY: Key knobs: n_estimators, max_samples, max_features, bootstrap.

@page v=107 viz=bootstrap title="Bagging regressors" vp={"mode":"oob"}
cap: Rows a bag never drew (white) form its out-of-bag test set.
---
The same idea for regression: train regressors on bootstrap samples and **average** their predictions.

```python
from sklearn.ensemble import BaggingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor

br = BaggingRegressor(estimator=DecisionTreeRegressor(), n_estimators=300,
                      max_samples=0.8, oob_score=True, n_jobs=-1, random_state=0).fit(X_tr, y_tr)
print(br.oob_score_, r2_score(y_te, br.predict(X_te)))

grid = GridSearchCV(BaggingRegressor(random_state=0), {
    "estimator": [DecisionTreeRegressor(), KNeighborsRegressor()],
    "n_estimators": [50, 100, 300],
    "max_samples": [0.5, 0.8, 1.0],
    "max_features": [0.5, 1.0],
}, cv=5, scoring="r2").fit(X_tr, y_tr)
```

Bagged regression trees produce a **smoother** prediction curve than one tree: averaging many step functions with different step positions approximates a smooth curve.

Each model leaves about 37% of rows out of its sample — the **out-of-bag** rows give a free validation score (stop 113).

KEY: BaggingRegressor averages regressors trained on bootstrap samples.
KEY: Averaged trees give smoother, lower-variance predictions.

@page v=108 viz=forest title="Random forest: intuition"
cap: Many trees, each grown on a bootstrap sample with random features per split, vote together.
---
A **random forest** is bagging of decision trees **plus one extra source of randomness**: at every split, each tree considers only a **random subset of features** (`max_features`).

## Why the extra randomness

With plain bagging, if one feature is very strong, almost every tree splits on it first, so the trees look alike — highly correlated — and averaging them helps less. Restricting features at each split forces trees to explore other features, **decorrelating** them, so averaging cancels more variance.

## The algorithm

For $b = 1..B$:
1. Draw a bootstrap sample.
2. Grow a deep tree; at every node, choose the best split among $m$ randomly chosen features ($m \approx \sqrt{d}$ for classification).

Predict by majority vote (classification) or average (regression).

```python
from sklearn.ensemble import RandomForestClassifier
rf = RandomForestClassifier(n_estimators=500, n_jobs=-1, random_state=0).fit(X_tr, y_tr)
rf.score(X_te, y_te)
```

## Why it's so popular

Strong accuracy out of the box, few hyperparameters that matter, no scaling, robust to outliers and noise, handles high dimensions, gives feature importances and OOB scores, parallelises across cores.

KEY: Random forest = bagged trees + random feature subsets at each split.
KEY: Feature randomness decorrelates trees so averaging works better.

@page v=109 viz=forest title="Why random forests work: bias and variance" vp={"mode":"bv"}
cap: Each tree is noisy on its own; together their errors average out.
---
A single fully grown tree has **low bias** (it can fit almost any pattern) but **high variance** (it changes a lot with the data). Random forests keep the low bias and slash the variance.

Recall the variance of an average of $B$ models with variance $\sigma^2$ and pairwise correlation $\rho$:

$$\text{Var}(\bar f) = \rho\,\sigma^2 + \frac{1-\rho}{B}\,\sigma^2$$

- Adding trees ($B \uparrow$) kills the second term.
- Random feature selection lowers $\rho$, shrinking the first term — the part bagging alone can't reduce.

## Practical consequences

- Random forests rarely overfit badly as you add trees — more trees just stabilise predictions.
- They can still overfit noisy data if individual trees are extremely deep; `min_samples_leaf` and `max_depth` help.
- Too small `max_features` raises bias (trees too random); too large raises correlation. $\sqrt{d}$ is a good middle.

The video shows this empirically: a single tree's decision boundary is jagged and overfit; the forest's boundary is smooth and generalises better.

KEY: Trees: low bias, high variance → averaging decorrelated trees cuts variance.
KEY: More trees don't cause overfitting; deep noisy trees can.

@page v=110 viz=forest title="Bagging vs random forest"
cap: In a random forest, feature sampling happens at every node, not once per tree.
---
| | Bagging (with trees) | Random forest |
|---|---|---|
| Base learner | any algorithm | decision trees only |
| Row sampling | bootstrap per model | bootstrap per tree |
| Feature sampling | optional, **once per model** (random subspace) | **at every split (node level)** |
| Tree correlation | higher | lower |
| Typical accuracy | good | usually better |

The key, frequently confused point: `BaggingClassifier(max_features=0.5)` picks a feature subset **once per tree** — the whole tree uses those features. A random forest re-samples features **at every node**, so a single tree can still use all features, just not all at every split. Node-level sampling gives more diversity.

```python
# bagging with tree-level feature sampling
BaggingClassifier(estimator=DecisionTreeClassifier(), max_features=0.5, n_estimators=500)
# node-level feature sampling (≈ random forest)
BaggingClassifier(estimator=DecisionTreeClassifier(max_features="sqrt"), n_estimators=500)
RandomForestClassifier(max_features="sqrt", n_estimators=500)
```

**Extra Trees** (`ExtraTreesClassifier`) go further: random thresholds too, not just random features — even more decorrelated and faster.

KEY: Bagging samples features per model; random forests sample per split.
KEY: Node-level randomness gives less correlated trees.

@page v=111 viz=search title="Random forest hyperparameters" vp={"mode":"random"}
cap: Every point is one hyperparameter combination; the surface is the cross-validated score.
---
| Hyperparameter | Default | Effect |
|---|---|---|
| `n_estimators` | 100 | More trees = more stable; plateaus around 200–1000 |
| `max_features` | `"sqrt"` (clf), `1.0` (reg) | Features per split; lower = more diverse trees |
| `max_depth` | None | Limit tree depth to reduce overfitting and model size |
| `min_samples_split` / `min_samples_leaf` | 2 / 1 | Larger = smoother, less overfit |
| `max_samples` | None (= n) | Bootstrap sample size; smaller = faster, more diverse |
| `bootstrap` | True | False = each tree sees all rows |
| `criterion` | gini / squared_error | Split quality measure |
| `class_weight` | None | `"balanced"` or `"balanced_subsample"` for imbalance |
| `oob_score` | False | Compute out-of-bag score |
| `n_jobs` | None | `-1` uses all cores |
| `max_leaf_nodes`, `min_impurity_decrease`, `ccp_alpha` | — | Further pruning controls |

Priorities when tuning: `max_features`, then `min_samples_leaf` / `max_depth`, then `max_samples`. `n_estimators` should simply be "large enough" — check that the OOB score has flattened.

KEY: Tune max_features and leaf/depth limits first.
KEY: n_estimators: as many as you can afford, until scores plateau.

@page v=112 viz=search title="Hyperparameter tuning: GridSearchCV and RandomizedSearchCV" vp={"mode":"grid"}
cap: Grid search evaluates every point on a regular grid of settings.
---
## GridSearchCV

Tries **every combination** in a grid, each scored with k-fold cross-validation.

```python
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
param_grid = {
    "n_estimators": [100, 300, 500],
    "max_features": ["sqrt", 0.5, 1.0],
    "max_depth": [None, 10, 20],
    "min_samples_leaf": [1, 3, 5],
    "max_samples": [0.5, 0.75, 1.0],
}
gs = GridSearchCV(RandomForestClassifier(random_state=0, n_jobs=-1), param_grid,
                  cv=5, scoring="accuracy", n_jobs=-1, verbose=1).fit(X_tr, y_tr)
gs.best_params_, gs.best_score_
pd.DataFrame(gs.cv_results_).sort_values("rank_test_score").head()
```

3×3×3×3×3 = 243 combinations × 5 folds = 1,215 fits. Grids explode exponentially.

## RandomizedSearchCV

Samples a fixed number of random combinations, possibly from continuous distributions. Usually finds a near-best setting far faster, because only a few hyperparameters really matter.

```python
from scipy.stats import randint, uniform
rs = RandomizedSearchCV(RandomForestClassifier(random_state=0, n_jobs=-1), {
    "n_estimators": randint(100, 1000),
    "max_features": uniform(0.1, 0.9),
    "min_samples_leaf": randint(1, 10),
}, n_iter=60, cv=5, random_state=0, n_jobs=-1).fit(X_tr, y_tr)
```

Workflow: random search to find the promising region, then a small grid around it. `HalvingGridSearchCV` / `HalvingRandomSearchCV` (successive halving) discard bad candidates early. Bayesian optimisation (Optuna, Line 15) is the next step up.

Always keep a **test set untouched** by tuning — the CV score of the best configuration is optimistically biased.

KEY: Grid search is exhaustive; random search is cheaper and usually as good.
KEY: Keep a final hold-out set the search never sees.

@page v=113 viz=bootstrap title="OOB score: out-of-bag evaluation" vp={"mode":"oob"}
cap: Every tree has its own unseen rows; scoring each row only with trees that didn't train on it gives a free validation score.
---
Each bootstrap sample leaves out about **36.8%** of rows ($(1-1/n)^n \approx e^{-1}$). For each training row, some trees never saw it. Predict that row using **only those trees**, and compare with its true label. Averaged over all rows, this is the **out-of-bag (OOB) score**.

It behaves like cross-validation — an honest estimate of generalisation — at almost no extra cost, without setting aside a validation set.

```python
rf = RandomForestClassifier(n_estimators=500, oob_score=True, n_jobs=-1, random_state=0).fit(X_tr, y_tr)
rf.oob_score_                                 # accuracy by default
rf.oob_decision_function_[:5]                 # OOB class probabilities per row

# choose n_estimators by watching OOB error
errs = []
rf = RandomForestClassifier(warm_start=True, oob_score=True, random_state=0)
for n in range(50, 801, 50):
    rf.set_params(n_estimators=n).fit(X_tr, y_tr)
    errs.append(1 - rf.oob_score_)
```

Caveats: with few trees some rows have no OOB predictions (warnings); with `bootstrap=False` there's no OOB set. For time series, neither OOB nor shuffled CV is valid.

KEY: OOB rows (~37%) give each tree a built-in test set.
KEY: `oob_score_` ≈ cross-validated performance, for free.

@page v=114 viz=importance title="Feature importance in random forests and decision trees"
cap: Normalised impurity-decrease importances: the petal measurements dominate.
---
## Impurity-based importance (MDI)

For one tree, a feature's importance is the **total weighted impurity decrease** from all splits on it:

$$\text{imp}(f) = \sum_{\text{nodes } t \text{ split on } f} \frac{n_t}{n}\Big[I(t) - \frac{n_{t_L}}{n_t}I(t_L) - \frac{n_{t_R}}{n_t}I(t_R)\Big]$$

normalised to sum to 1. A forest averages it over trees.

```python
imp = pd.Series(rf.feature_importances_, index=X_tr.columns).sort_values(ascending=False)
imp.plot.barh()
```

## Beware

MDI is computed on **training data** and is biased towards **high-cardinality** and continuous features (more possible split points), and it splits credit between correlated features.

## Permutation importance

Shuffle one column at a time on **validation data** and measure how much the score drops. Model-agnostic and more trustworthy:

```python
from sklearn.inspection import permutation_importance
r = permutation_importance(rf, X_te, y_te, n_repeats=10, random_state=0, n_jobs=-1)
pd.Series(r.importances_mean, index=X_te.columns).sort_values()
```

Uses: feature selection (`SelectFromModel(rf, threshold="median")`), sanity checks (a leaky ID column with huge importance is a red flag), and explaining the model. For per-prediction explanations, use SHAP values (see the 2026 line).

KEY: feature_importances_ = mean impurity decrease, normalised.
KEY: It's biased; confirm with permutation importance on held-out data.
