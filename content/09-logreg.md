@chapter id=logreg n=9 color=#0a5cff title="Logistic Regression & Classification Metrics" short="Logistic regression" viz=sigmoid
cap: Logistic regression wraps a linear score in a sigmoid, producing a probability surface over the feature plane.
---
Classification starts here. You'll build logistic regression the way the playlist does — from the **perceptron trick** to the **sigmoid**, **maximum likelihood** and **log loss**, then gradient descent from scratch. Then you'll learn how to judge a classifier properly: confusion matrix, precision, recall, F1, ROC-AUC — and finish with softmax for many classes, non-linear boundaries and hyperparameters.

@page v=70 viz=perceptron title="Logistic regression part 1: the perceptron trick"
cap: The line moves each time it misclassifies a randomly chosen point, until the classes are separated.
---
A linear classifier draws a line (hyperplane) $w_1 x_1 + w_2 x_2 + w_0 = 0$. Points with a positive score are class 1, negative are class 0.

## The perceptron trick

Start with any line. Repeatedly:

1. Pick a random training point.
2. If it's correctly classified, do nothing.
3. If a **positive point is on the negative side**, move the line towards it: $w \leftarrow w + \eta\,x$.
4. If a **negative point is on the positive side**, move the line away: $w \leftarrow w - \eta\,x$.

(Here $x$ includes a constant 1 for the bias.) Both cases fit one rule:

$$w \leftarrow w + \eta\,(y_i - \hat y_i)\,x_i, \qquad \hat y_i = \text{step}(w^\top x_i)$$

Changing $w_0$ shifts the line; changing $w_1, w_2$ rotates it.

## The problem

If the data is linearly separable, the perceptron finds *a* separating line — but not necessarily a good one. Once nothing is misclassified it stops, even if the line passes right next to points. There's no notion of "how confident". That's what the sigmoid fixes.

KEY: The perceptron nudges the line towards misclassified points: w ← w + η(y − ŷ)x.
KEY: It stops at any separating line, not the best one.

@page v=71 viz=perceptron title="Logistic regression part 2: perceptron code"
cap: Each highlighted point triggers an update; the counter shows how many corrections the line needed.
---
```python
import numpy as np
from sklearn.datasets import make_classification

X, y = make_classification(n_samples=100, n_features=2, n_informative=1, n_redundant=0,
                           n_classes=2, n_clusters_per_class=1, class_sep=10, random_state=41)

def step(z):
    return 1 if z > 0 else 0

def perceptron(X, y, lr=0.1, epochs=1000):
    X = np.insert(X, 0, 1, axis=1)          # bias column
    w = np.ones(X.shape[1])
    for _ in range(epochs):
        i = np.random.randint(len(X))
        y_hat = step(X[i] @ w)
        w = w + lr * (y[i] - y_hat) * X[i]
    return w[0], w[1:]

intercept, coef = perceptron(X, y)
m = -coef[0] / coef[1]; b = -intercept / coef[1]     # line y = m x + b for plotting
```

Animating the line after every update shows it rotating and shifting until it separates the two blobs. Compare with `sklearn.linear_model.LogisticRegression` on the same data: logistic regression places its line in a more balanced position, because every point — not just misclassified ones — pulls on it.

`sklearn.linear_model.Perceptron` is the library version (it's `SGDClassifier` with `loss="perceptron"`).

KEY: About ten lines of NumPy implement the perceptron.
KEY: Logistic regression's line is better placed because every point contributes.

@page v=72 viz=sigmoid title="Logistic regression part 3: the sigmoid function" vp={"mode":"curve"}
cap: The sigmoid squeezes any score z into a probability between 0 and 1, crossing 0.5 at z = 0.
---
Replace the hard step with a smooth **sigmoid**:

$$\sigma(z) = \frac{1}{1+e^{-z}}, \qquad z = w^\top x + b$$

- $z \to +\infty \Rightarrow \sigma \to 1$; $z \to -\infty \Rightarrow \sigma \to 0$; $\sigma(0) = 0.5$.
- The output is read as $P(y=1 \mid x)$.
- Points far from the line get probabilities near 0 or 1; points near it get about 0.5.

## The improved update

Use the probability instead of the 0/1 step in the perceptron rule:

$$w \leftarrow w + \eta\,(y_i - \sigma(w^\top x_i))\,x_i$$

Now **correctly classified points also push** — gently away, by an amount that shrinks as they get further from the line. Every point influences the line's position, which centres it between the classes.

## Log-odds

Inverting the sigmoid shows logistic regression is linear in the **log-odds**:

$$\log\frac{p}{1-p} = w^\top x + b$$

A coefficient $w_j$ means a one-unit increase in $x_j$ multiplies the odds by $e^{w_j}$.

KEY: σ(z) = 1/(1+e⁻ᶻ) turns scores into probabilities.
KEY: Logistic regression is linear in the log-odds.

@page v=73 viz=losscurve title="Logistic regression part 4: loss function, maximum likelihood, log loss"
cap: Log loss: when the truth is y = 1, the loss explodes as the predicted probability approaches 0.
---
We need a loss to minimise. Squared error with a sigmoid is non-convex — bad for gradient descent. Instead use **maximum likelihood**.

## Likelihood

The model gives $p_i = \sigma(w^\top x_i)$. The probability of observing label $y_i \in \{0,1\}$ is $p_i^{y_i}(1-p_i)^{1-y_i}$. Assuming independent rows, the likelihood of all the data is the product:

$$\mathcal{L}(w) = \prod_i p_i^{\,y_i}(1-p_i)^{1-y_i}$$

Choose $w$ to **maximise** it. Products of many small numbers underflow, so take the log, and flip the sign to get a loss to minimise:

## Binary cross-entropy (log loss)

$$L(w) = -\frac{1}{n}\sum_i \Big[y_i \log p_i + (1-y_i)\log(1-p_i)\Big]$$

- If $y_i = 1$, the loss is $-\log p_i$: zero when $p_i = 1$, huge when $p_i \to 0$.
- If $y_i = 0$, the loss is $-\log(1-p_i)$.
- Confident wrong answers are punished severely.

This loss is **convex** in $w$, so gradient descent finds the global minimum. There's no closed-form solution.

```python
from sklearn.metrics import log_loss
log_loss(y_te, clf.predict_proba(X_te)[:, 1])
```

KEY: Maximise likelihood ⇔ minimise binary cross-entropy.
KEY: Log loss is convex and punishes confident mistakes.

@page v=74 viz=sigmoid title="Derivative of the sigmoid function" vp={"mode":"dsig"}
cap: The sigmoid (blue) and its derivative (red), which peaks at 0.25 where the sigmoid is steepest.
---
Gradient descent needs $\frac{d\sigma}{dz}$. Start from $\sigma(z) = (1+e^{-z})^{-1}$:

$$\frac{d\sigma}{dz} = \frac{e^{-z}}{(1+e^{-z})^2} = \frac{1}{1+e^{-z}}\cdot\frac{e^{-z}}{1+e^{-z}} = \sigma(z)\,\big(1-\sigma(z)\big)$$

because $\frac{e^{-z}}{1+e^{-z}} = 1 - \frac{1}{1+e^{-z}}$.

## Why it matters

- It's cheap: once you have $\sigma(z)$, the derivative is one multiplication.
- Its maximum is $0.25$ at $z = 0$; it's nearly zero for large $|z|$. In deep networks, multiplying many such small numbers causes the **vanishing gradient** problem — one reason ReLU replaced sigmoid in hidden layers.
- Combined with log loss, the $\sigma(1-\sigma)$ terms cancel, leaving a remarkably simple gradient (next stop).

KEY: σ′(z) = σ(z)(1 − σ(z)), max 0.25.
KEY: Small derivatives far from 0 cause vanishing gradients in deep nets.

@page v=75 viz=sigmoid title="Logistic regression part 5: gradient descent and code from scratch"
cap: As training proceeds the sigmoid surface sharpens to separate the two classes.
---
## The gradient

With $\hat y = \sigma(Xw)$ and log loss $L$, the chain rule and $\sigma' = \sigma(1-\sigma)$ give:

$$\nabla_w L = -\frac{1}{n} X^\top (y - \hat y)$$

— exactly the same form as linear regression's gradient, with $\hat y$ now a probability. The update:

$$w \leftarrow w + \frac{\eta}{n} X^\top (y - \sigma(Xw))$$

```python
import numpy as np
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def logistic_gd(X, y, lr=0.5, epochs=5000):
    X = np.insert(X, 0, 1, axis=1)
    w = np.ones(X.shape[1])
    for _ in range(epochs):
        y_hat = sigmoid(X @ w)
        w = w + lr * X.T @ (y - y_hat) / len(X)
    return w[0], w[1:]

intercept, coef = logistic_gd(X, y)
```

Compare with `LogisticRegression(C=np.inf)` (no regularisation) — the lines should coincide.

KEY: Gradient = −(1/n)·Xᵀ(y − ŷ) — same shape as linear regression's.
KEY: Batch GD on log loss reproduces sklearn's unregularised solution.

@page v=76 viz=confusion title="Accuracy and the confusion matrix"
cap: As the threshold moves, counts flow between the four cells — true/false positives and negatives.
---
**Accuracy** = correct predictions / all predictions. Simple — and misleading on imbalanced data: if 99% of transactions are legitimate, a model that always says "legit" is 99% accurate and useless.

## The confusion matrix

| | Predicted positive | Predicted negative |
|---|---|---|
| **Actual positive** | True Positive (TP) | False Negative (FN) — *Type II error* |
| **Actual negative** | False Positive (FP) — *Type I error* | True Negative (TN) |

$$\text{Accuracy} = \frac{TP+TN}{TP+TN+FP+FN}$$

- **Type I error** (false positive): an innocent email flagged as spam.
- **Type II error** (false negative): a sick patient told they're healthy.

Which error is worse depends on the problem — that decides which metric to optimise.

```python
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay
y_pred = clf.predict(X_te)
accuracy_score(y_te, y_pred)
confusion_matrix(y_te, y_pred)
ConfusionMatrixDisplay.from_estimator(clf, X_te, y_te)
```

For multi-class problems the matrix is $k \times k$; the diagonal holds correct predictions and off-diagonal cells show which classes get confused.

KEY: Accuracy fails on imbalanced data.
KEY: The confusion matrix shows the type of every error.

@page v=77 viz=confusion title="Precision, recall and F1 score" vp={"mode":"pr"}
cap: Raising the threshold increases precision and lowers recall; F1 balances the two.
---
$$\text{Precision} = \frac{TP}{TP+FP} \qquad \text{Recall} = \frac{TP}{TP+FN} \qquad F_1 = \frac{2\,PR}{P+R}$$

- **Precision**: of everything flagged positive, how much really was? Optimise it when **false positives are costly** — a spam filter must not bin your job offer.
- **Recall** (sensitivity, TPR): of all real positives, how many did we catch? Optimise it when **false negatives are costly** — cancer screening, fraud.
- **F1**: the harmonic mean, high only if both are high. Use it when both matter and data is imbalanced.

Moving the decision threshold trades one against the other.

## Multi-class averages

- **macro**: average the per-class scores equally.
- **weighted**: weight by each class's support.
- **micro**: pool all TP/FP/FN first (equals accuracy for single-label problems).

```python
from sklearn.metrics import precision_score, recall_score, f1_score, classification_report
print(classification_report(y_te, y_pred, digits=3))
f1_score(y_te, y_pred, average="macro")
```

NEW: scikit-learn's `TunedThresholdClassifierCV` (since 1.5) picks the decision threshold that maximises a metric of your choice with cross-validation — instead of the default 0.5.

KEY: Precision guards against false positives; recall against false negatives.
KEY: F1 balances them; choose macro/weighted averaging for multi-class.

@page v=78 viz=roc title="ROC curve and ROC-AUC"
cap: Sliding the threshold (amber) across the two score distributions traces the ROC curve point by point.
---
A classifier outputs scores; a threshold turns them into labels. The **ROC curve** plots, for every threshold:

$$\text{TPR} = \frac{TP}{TP+FN}\;(\text{recall}) \qquad\text{vs}\qquad \text{FPR} = \frac{FP}{FP+TN}$$

- Threshold very high → nothing positive → (0, 0).
- Threshold very low → everything positive → (1, 1).
- A perfect model hugs the top-left corner; random guessing follows the diagonal.

## AUC

The **area under the ROC curve** summarises it in one number: 1.0 perfect, 0.5 random. It equals the probability that a random positive scores higher than a random negative — threshold-independent.

```python
from sklearn.metrics import roc_curve, roc_auc_score, RocCurveDisplay
proba = clf.predict_proba(X_te)[:, 1]
fpr, tpr, thr = roc_curve(y_te, proba)
roc_auc_score(y_te, proba)
best = thr[np.argmax(tpr - fpr)]          # Youden's J: a balanced threshold
RocCurveDisplay.from_estimator(clf, X_te, y_te)
```

## ROC vs precision–recall curves

With heavy class imbalance, ROC can look optimistic because TN is huge and FPR stays small. The **precision–recall curve** (`PrecisionRecallDisplay`, average precision) is more informative then.

KEY: ROC = TPR vs FPR across all thresholds; AUC summarises it.
KEY: AUC = P(score of a positive > score of a negative).
KEY: For rare positives, prefer precision–recall curves.

@page v=79 viz=softmax title="Softmax regression (multinomial logistic regression)"
cap: Three probability surfaces, one per class; they sum to 1 at every point.
---
For $K > 2$ classes, give each class its own weight vector $w_k$ and score $z_k = w_k^\top x$. **Softmax** turns scores into probabilities:

$$P(y=k\mid x) = \frac{e^{z_k}}{\sum_{j=1}^{K} e^{z_j}}$$

All outputs are positive and sum to 1. The loss is **categorical cross-entropy**:

$$L = -\frac1n \sum_i \sum_k y_{ik}\log p_{ik}$$

where $y_{ik}$ is 1 for the true class (one-hot). With $K = 2$ it reduces to the sigmoid and binary log loss.

The alternative, **one-vs-rest (OvR)**, trains $K$ separate binary classifiers and picks the most confident.

```python
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
softmax = LogisticRegression().fit(X_tr, y_tr)          # multinomial by default for K > 2
softmax.predict_proba(X_te[:3]).round(3)
ovr = OneVsRestClassifier(LogisticRegression()).fit(X_tr, y_tr)
```

NEW: The `multi_class` parameter of `LogisticRegression` was deprecated in 1.5 and later removed. Multinomial (softmax) is used automatically for more than two classes; wrap in `OneVsRestClassifier` if you want OvR.

KEY: Softmax generalises the sigmoid to K classes.
KEY: Loss = categorical cross-entropy.

@page v=80 viz=sigmoid title="Polynomial features in logistic regression" vp={"mode":"ring"}
cap: With x₁² and x₂² as features, logistic regression draws a circle and separates the inner class from the ring.
---
Logistic regression's boundary $w^\top x + b = 0$ is a straight line. Data like concentric rings can't be split by a line. Add **polynomial features** and the boundary becomes curved in the original space:

$$z = w_0 + w_1 x_1 + w_2 x_2 + w_3 x_1^2 + w_4 x_1 x_2 + w_5 x_2^2$$

A boundary $x_1^2 + x_2^2 = r^2$ is a circle — linear in the new features.

```python
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.inspection import DecisionBoundaryDisplay

clf = make_pipeline(PolynomialFeatures(degree=3), StandardScaler(), LogisticRegression(C=1.0))
clf.fit(X_tr, y_tr)
DecisionBoundaryDisplay.from_estimator(clf, X_tr, response_method="predict")
```

As degree grows the boundary becomes wigglier and can overfit — control it with regularisation (`C`) and choose the degree by cross-validation. The same idea, done implicitly, is the **kernel trick** in SVMs (Line 11).

KEY: Polynomial features give logistic regression curved boundaries.
KEY: Pair high degrees with regularisation.

@page v=81 viz=search title="Logistic regression hyperparameters" vp={"mode":"grid"}
cap: A grid search over two hyperparameters: each rod is one combination's cross-validated score.
---
| Parameter | Meaning | Typical values |
|---|---|---|
| `C` | **Inverse** regularisation strength: smaller C = stronger penalty | 0.001 – 100 (log scale) |
| `l1_ratio` | Penalty type: 0 = L2 (Ridge), 1 = L1 (Lasso), between = ElasticNet | 0, 0.5, 1 |
| `solver` | Optimiser: `lbfgs` (default), `liblinear` (small data), `newton-cholesky` (many rows, few features), `saga` (large data; supports all penalties) | — |
| `max_iter` | Iterations before stopping; raise if you see convergence warnings | 100 – 5000 |
| `class_weight` | `"balanced"` reweights rare classes | None / balanced |
| `fit_intercept`, `tol` | Intercept on/off, stopping tolerance | — |

```python
from sklearn.model_selection import GridSearchCV
pipe = make_pipeline(StandardScaler(), LogisticRegression(solver="saga", max_iter=5000))
grid = GridSearchCV(pipe, {
    "logisticregression__C": np.logspace(-3, 2, 6),
    "logisticregression__l1_ratio": [0.0, 0.5, 1.0],
}, cv=5, scoring="f1_macro", n_jobs=-1).fit(X_tr, y_tr)
grid.best_params_
```

NEW: In scikit-learn 1.8 the `penalty` parameter of LogisticRegression was **deprecated** (to be removed in 1.10). Use `l1_ratio` and `C` instead: `l1_ratio=0` for L2, `1` for L1, values in between for ElasticNet, and `C=np.inf` for no penalty. The default `l1_ratio` is now 0.0.

KEY: C is the inverse of regularisation strength.
KEY: Choose the penalty with l1_ratio (new API), the solver by data size.
KEY: Scale features and tune C on a log grid.
