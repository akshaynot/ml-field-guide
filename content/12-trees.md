@chapter id=trees n=12 color=#00a3b4 title="Decision Trees" short="Decision trees" viz=tree
cap: A tree cuts the feature space with axis-parallel splits, one wall at a time.
---
Decision trees ask a sequence of yes/no questions about the features. They're intuitive, need no scaling, handle mixed data and capture interactions — and they're the building block for every ensemble in Lines 13 and 14. This line covers how trees choose splits (entropy, Gini, information gain), how to stop them overfitting, regression trees, and how to visualise them.

@page v=97 viz=tree title="Decision trees: entropy, Gini and information gain"
cap: Each new wall is the split that most reduces impurity in the region it cuts.
---
A tree is a flowchart: each internal node tests one feature against a threshold, each leaf gives a prediction. Geometrically, every split is an **axis-parallel cut**, so the tree partitions the space into rectangles.

## How to choose a split: impurity

**Entropy** (in bits) of a node with class proportions $p_k$:

$$H = -\sum_k p_k \log_2 p_k$$

0 for a pure node; 1 for a 50/50 binary node.

**Gini impurity**:

$$G = 1 - \sum_k p_k^2$$

0 when pure; 0.5 at 50/50 for two classes. Gini is slightly faster (no log) and usually gives similar trees.

## Information gain

For a split of parent $P$ into children $L$ and $R$:

$$IG = H(P) - \Big(\frac{n_L}{n}H(L) + \frac{n_R}{n}H(R)\Big)$$

The algorithm (CART) tries every feature and every threshold, picks the split with the **highest information gain** (largest impurity decrease), and recurses on each child until leaves are pure or a stopping rule fires. For numeric features, candidate thresholds are midpoints between sorted values.

```python
from sklearn.tree import DecisionTreeClassifier, plot_tree
tree = DecisionTreeClassifier(criterion="gini", random_state=0).fit(X_tr, y_tr)
plot_tree(tree, feature_names=X_tr.columns, filled=True, max_depth=3)
```

KEY: Entropy and Gini measure node impurity.
KEY: Choose the split with maximum information gain; recurse greedily.
KEY: Trees create axis-parallel, rectangular regions.

@page v=98 viz=impurity title="Decision trees: hyperparameters, overfitting and underfitting"
cap: Entropy (blue) and Gini (red) both peak at a 50/50 mix and vanish for pure nodes.
---
Left alone, a tree keeps splitting until every leaf is pure — memorising the training data, noise included. That's **overfitting** (high variance). Hyperparameters limit growth (**pre-pruning**):

| Hyperparameter | Effect |
|---|---|
| `max_depth` | Maximum levels; the main complexity knob |
| `min_samples_split` | Minimum rows needed to split a node |
| `min_samples_leaf` | Minimum rows in each leaf — smooths predictions |
| `max_leaf_nodes` | Cap on the number of leaves |
| `max_features` | Features considered per split (adds randomness) |
| `min_impurity_decrease` | Split only if impurity drops by at least this much |
| `criterion` | `gini`, `entropy` or `log_loss` |
| `ccp_alpha` | **Post-pruning**: cost-complexity pruning after growing |

Too-strict settings (e.g. `max_depth=1`, a "stump") **underfit**. Find the middle with cross-validation:

```python
grid = GridSearchCV(DecisionTreeClassifier(random_state=0), {
    "max_depth": [2, 3, 4, 5, 6, 8, None],
    "min_samples_leaf": [1, 5, 10, 20],
    "ccp_alpha": [0.0, 0.001, 0.01],
}, cv=5).fit(X_tr, y_tr)
```

## Strengths and weaknesses

Strengths: interpretable, no scaling, handles numbers and categories, non-linear, fast prediction, missing-value support in recent scikit-learn. Weaknesses: high variance (small data changes → different tree), axis-parallel boundaries, greedy (not globally optimal). Ensembles fix the variance.

KEY: Unconstrained trees overfit; limit depth, leaf size or prune.
KEY: Tune with cross-validation.

@page v=99 viz=tree title="Regression trees" vp={"mode":"reg"}
cap: Deeper regression trees fit the curve with finer steps; each step is the mean of a leaf.
---
For regression, a tree predicts the **mean target value of the training rows in each leaf**. The prediction is a step function.

## Split criterion

Instead of entropy, minimise the squared error (variance) in the children:

$$\text{split cost} = \sum_{i\in L} (y_i - \bar y_L)^2 + \sum_{i \in R} (y_i - \bar y_R)^2$$

— equivalently, maximise the **variance reduction**. Alternatives: `absolute_error` (median leaves, robust to outliers), `poisson` for counts.

```python
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import cross_val_score
for d in [1, 2, 3, 6, None]:
    reg = DecisionTreeRegressor(max_depth=d, min_samples_leaf=5, random_state=0)
    print(d, cross_val_score(reg, X, y, cv=5, scoring="r2").mean())
```

## Things to know

- Trees **can't extrapolate**: outside the training range they predict the edge leaf's constant value. Linear models can.
- Deep regression trees overfit just like classification trees.
- They're the base learner in gradient boosting (Line 14).

NEW: In scikit-learn 1.9, `criterion="friedman_mse"` was found to behave identically to `"squared_error"` in trees; use `"squared_error"`.

KEY: Leaves predict the mean; splits minimise squared error.
KEY: Trees can't extrapolate beyond the training range.

@page v=100 viz=tree title="Visualising decision trees with dtreeviz"
cap: Each wall is labelled with its rule — exactly what a tree diagram shows node by node.
---
Interpretability is a decision tree's superpower, so visualise it well.

## Built-in options

```python
from sklearn.tree import plot_tree, export_text
plot_tree(tree, feature_names=list(X.columns), class_names=["no", "yes"], filled=True, rounded=True)
print(export_text(tree, feature_names=list(X.columns)))
```

## dtreeviz

`dtreeviz` draws each node with the **distribution of the data** at that split (histograms or scatter plots), the threshold marked, and leaves showing class counts — far easier to read than boxes of numbers. It can also trace the path a single prediction takes.

```python
# pip install dtreeviz
import dtreeviz
viz = dtreeviz.model(tree, X_train=X_tr, y_train=y_tr,
                     feature_names=list(X.columns), target_name="species",
                     class_names=list(iris.target_names))
viz.view()                                   # full tree
viz.view(x=X_te.iloc[0])                     # highlight one prediction's path
viz.view(orientation="LR", depth_range_to_display=(0, 2))
viz.leaf_sizes(); viz.ctree_leaf_distributions()
```

It works for scikit-learn, XGBoost, LightGBM and Spark trees, for both classification and regression.

KEY: plot_tree and export_text are built-in; dtreeviz shows data distributions per node.
KEY: Trace individual predictions to explain them.
