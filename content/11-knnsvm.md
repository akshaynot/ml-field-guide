@chapter id=knnsvm n=11 color=#00a05a title="K-Nearest Neighbours & Support Vector Machines" short="KNN & SVM" viz=svm vp={"mode":"intuition"}
cap: An SVM finds the widest street that separates two classes.
---
Two geometric classifiers. **KNN** is the simplest possible idea — look at your neighbours — and a perfect example of instance-based learning. **SVMs** find the boundary with the widest margin, and with the **kernel trick** they draw complex non-linear boundaries efficiently.

@page v=91 viz=knn title="K-Nearest Neighbours (KNN)"
cap: The white query point finds its five nearest neighbours (lines) and takes the majority colour.
---
To classify a new point, **KNN** finds the $k$ closest training points and takes a **majority vote** (classification) or the **average** (regression). No training step — the data is the model.

## Distance

$$\text{Euclidean: } d(a,b) = \sqrt{\sum_j (a_j-b_j)^2} \qquad \text{Manhattan: } \sum_j |a_j-b_j|$$

Both are special cases of Minkowski distance with $p = 2$ and $p = 1$. **Scale features first** — distance is meaningless across different units.

## Choosing k

- Small $k$ (1–3): wiggly boundary, low bias, **high variance** — overfits noise.
- Large $k$: smooth boundary, **high bias** — underfits.
- Use an **odd** $k$ for binary problems to avoid ties; pick $k$ by cross-validation. A common starting point is $\sqrt{n}$.

```python
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import GridSearchCV
pipe = make_pipeline(StandardScaler(), KNeighborsClassifier())
grid = GridSearchCV(pipe, {"kneighborsclassifier__n_neighbors": range(1, 31, 2),
                           "kneighborsclassifier__weights": ["uniform", "distance"]}, cv=5).fit(X_tr, y_tr)
```

## Failure cases

- **Large datasets**: prediction scans everything (KD-trees and ball trees help in low dimensions).
- **High dimensions**: the curse of dimensionality makes all points roughly equidistant.
- **Outliers and imbalance**: majority classes dominate votes — use `weights="distance"`.
- **Not interpretable** and no feature importance.

KEY: KNN predicts from the k nearest points — vote or average.
KEY: Scale features; tune k (small k overfits, large k underfits).
KEY: Slow at prediction and weak in high dimensions.

@page v=92 viz=svm title="Support vector machines: geometric intuition" vp={"mode":"intuition"}
cap: The street widens until it touches the nearest points — the support vectors (ringed).
---
Many lines can separate two classes. Which is best? An **SVM** picks the one with the **maximum margin** — the widest "street" with no points inside.

## Vocabulary

- **Hyperplane**: the decision boundary $w^\top x + b = 0$ (the middle of the street).
- **Margin planes**: $w^\top x + b = +1$ and $w^\top x + b = -1$ (the kerbs).
- **Margin**: the street's width, $\dfrac{2}{\lVert w\rVert}$.
- **Support vectors**: the points lying on the kerbs. Only they determine the boundary — move any other point (without crossing the kerb) and nothing changes.

## Why a wide margin?

A boundary far from both classes is less sensitive to small changes in the data — it generalises better. This is a form of built-in regularisation.

SVMs are excellent for small-to-medium datasets with many features (text, genomics), but don't scale well to hundreds of thousands of rows, and like KNN they need **scaled features**.

KEY: SVMs choose the maximum-margin hyperplane.
KEY: Only support vectors define it.
KEY: Margin = 2 / ‖w‖.

@page v=93 viz=svm title="Mathematics of SVM: hard margin" vp={"mode":"hard"}
cap: Every point stays on its side of the street: yᵢ(w·xᵢ + b) ≥ 1.
---
Label classes $y_i \in \{-1, +1\}$. We want every point on the correct side, outside the margin:

$$y_i\,(w^\top x_i + b) \ge 1 \quad \forall i$$

and the widest margin $2/\lVert w\rVert$ — equivalently, the smallest $\lVert w\rVert$:

$$\min_{w,b}\; \frac{1}{2}\lVert w\rVert^2 \quad \text{s.t. } y_i(w^\top x_i + b) \ge 1$$

This is a **convex quadratic programme** with a unique solution.

## The dual problem

Using Lagrange multipliers $\alpha_i \ge 0$, the problem becomes:

$$\max_{\alpha}\; \sum_i \alpha_i - \frac12\sum_{i,j} \alpha_i \alpha_j y_i y_j\, x_i^\top x_j \quad \text{s.t. } \sum_i \alpha_i y_i = 0,\; \alpha_i \ge 0$$

Two important facts fall out:
1. Only support vectors have $\alpha_i > 0$, and $w = \sum_i \alpha_i y_i x_i$.
2. The data appears only through **dot products** $x_i^\top x_j$ — the door to the kernel trick.

## The weakness

Hard margin requires perfectly separable data and is wrecked by a single outlier. Hence the soft margin.

KEY: Minimise ½‖w‖² subject to yᵢ(w·xᵢ + b) ≥ 1.
KEY: The dual depends only on dot products between points.

@page v=94 viz=svm title="Mathematics of SVM: soft margin" vp={"mode":"soft"}
cap: Points inside the street or on the wrong side get slack ξᵢ (amber), paid for in the objective.
---
Real data overlaps. Allow violations with **slack variables** $\xi_i \ge 0$:

$$\min_{w,b,\xi}\; \frac12\lVert w\rVert^2 + C\sum_i \xi_i \quad \text{s.t. } y_i(w^\top x_i+b) \ge 1-\xi_i,\; \xi_i \ge 0$$

- $\xi_i = 0$: correctly outside the margin.
- $0 < \xi_i \le 1$: inside the margin, still correct.
- $\xi_i > 1$: misclassified.

## The C hyperparameter

- **Large C**: violations are expensive → narrow margin, fits training data tightly → risk of **overfitting**.
- **Small C**: violations are cheap → wide margin, more errors tolerated → smoother, may **underfit**.

## Hinge loss view

The same problem is unconstrained minimisation of

$$\frac12\lVert w\rVert^2 + C\sum_i \max\big(0,\; 1 - y_i(w^\top x_i + b)\big)$$

— **hinge loss** plus L2 regularisation. That's how `SGDClassifier(loss="hinge")` and `LinearSVC` train linear SVMs on large data.

KEY: Slack variables allow margin violations; C prices them.
KEY: Large C → narrow margin (overfit risk); small C → wide margin.
KEY: Soft-margin SVM = hinge loss + L2 penalty.

@page v=95 viz=kernel title="The kernel trick: geometric intuition"
cap: Rings that no line can split in 2D become separable by a flat plane after lifting with z = x₁² + x₂².
---
When classes aren't linearly separable, map the data into a higher-dimensional space where they are. For concentric rings, add $z = x_1^2 + x_2^2$: the inner class sits low, the outer class high, and a flat plane separates them. Back in 2D that plane is a **circle**.

## The trick

Computing high-dimensional features explicitly is expensive (or impossible — the RBF kernel's space is infinite-dimensional). But the SVM dual uses only dot products. A **kernel** computes the dot product in the mapped space **directly from the original vectors**:

$$K(x, x') = \phi(x)^\top \phi(x')$$

## Common kernels

| Kernel | Formula | Notes |
|---|---|---|
| Linear | $x^\top x'$ | Plain SVM; best for text and many features |
| Polynomial | $(\gamma\,x^\top x' + r)^d$ | Feature interactions up to degree d |
| RBF (Gaussian) | $\exp(-\gamma\lVert x-x'\rVert^2)$ | Default; very flexible |
| Sigmoid | $\tanh(\gamma\,x^\top x' + r)$ | Neural-net-like; rarely best |

For example, with $x = (x_1, x_2)$, the kernel $(x^\top x')^2$ equals the dot product of $\phi(x) = (x_1^2, \sqrt2\,x_1x_2, x_2^2)$ — the 3D lift — without ever computing $\phi$.

KEY: Kernels compute dot products in a lifted space without building it.
KEY: A flat plane in the lifted space is a curved boundary in the original.
KEY: RBF is the default kernel.

@page v=96 viz=kernel title="The kernel trick: code example" vp={"mode":"code"}
cap: SVC with an RBF kernel separates the rings that defeat a linear model.
---
```python
from sklearn.datasets import make_circles
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

X, y = make_circles(n_samples=500, noise=0.1, factor=0.4, random_state=0)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=0)

for kernel in ["linear", "poly", "rbf"]:
    clf = make_pipeline(StandardScaler(), SVC(kernel=kernel, degree=2)).fit(X_tr, y_tr)
    print(kernel, clf.score(X_te, y_te))      # linear ≈ 0.5, poly/rbf ≈ 1.0

grid = GridSearchCV(make_pipeline(StandardScaler(), SVC(kernel="rbf")),
                    {"svc__C": [0.1, 1, 10, 100], "svc__gamma": ["scale", 0.01, 0.1, 1, 10]},
                    cv=5).fit(X_tr, y_tr)
```

## RBF hyperparameters

- **gamma** — how far one point's influence reaches. High gamma: tiny influence radius, very wiggly boundary (overfit). Low gamma: smooth boundary (underfit). `"scale"` = $1/(d\cdot\text{Var}(X))$ is a good default.
- **C** — as before: penalty for misclassification.

Tune them **together** on a log grid.

## Practical notes

- `SVC(probability=True)` adds probability estimates via internal cross-validation (slower).
- Training scales roughly $O(n^2)$–$O(n^3)$: for big data use `LinearSVC`, `SGDClassifier`, or approximate kernels (`Nystroem`, `RBFSampler`) plus a linear model.
- `SVR` does regression with an $\epsilon$-insensitive tube.

KEY: RBF SVM solves non-linear problems; tune C and gamma together.
KEY: For large datasets use linear SVMs or kernel approximations.
