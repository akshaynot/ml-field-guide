@chapter id=reg n=8 color=#e6261f title="Regularization: Ridge, Lasso & ElasticNet" short="Regularization" viz=regpath vp={"mode":"lasso"}
cap: As λ grows, Lasso shrinks coefficients and sets some exactly to zero.
---
Regularization fights overfitting by adding a **penalty on large coefficients** to the loss. Ridge (L2) shrinks all coefficients smoothly; Lasso (L1) shrinks and **selects** features by setting some to zero; ElasticNet mixes both. This line covers the geometry, the maths, gradient descent versions and the practical rules.

@page v=63 viz=regpath title="Ridge regression part 1: intuition and code" vp={"mode":"ridge"}
cap: Ridge shrinks every coefficient towards zero as λ increases — none reaches exactly zero.
---
An overfit linear model often has **huge coefficients**: it bends sharply to pass through noisy points. Ridge adds the squared size of the coefficients to the loss:

$$L_{ridge} = \sum_i (y_i - \hat y_i)^2 + \lambda \sum_{j=1}^{d} \beta_j^2$$

The intercept is not penalised. $\lambda$ (called `alpha` in scikit-learn) sets the strength:

- $\lambda = 0$ → ordinary least squares.
- $\lambda \to \infty$ → all slopes shrink towards 0 (the model predicts roughly the mean).

Shrinking slopes makes the line less steep and less sensitive to individual points: **variance falls, bias rises a little**, and test error usually drops.

```python
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

ridge = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(X_tr, y_tr)
best = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 50))).fit(X_tr, y_tr)
best[-1].alpha_
```

Always **scale** before regularising, otherwise the penalty hits features unequally just because of their units.

KEY: Ridge adds λ·Σβ² to the loss.
KEY: Larger λ → smaller coefficients → lower variance, higher bias.
KEY: Scale features first; pick λ with RidgeCV.

@page v=64 viz=constraint title="Ridge regression part 2: maths and code from scratch" vp={"mode":"ridge"}
cap: Loss contours (amber ellipses) grow until they touch the circular L2 constraint — the ridge solution.
---
## Simple (one-feature) case

Minimise $\sum (y_i - m x_i - b)^2 + \lambda m^2$. With $b = \bar y - m\bar x$:

$$m = \frac{\sum (x_i-\bar x)(y_i-\bar y)}{\sum (x_i-\bar x)^2 + \lambda}$$

The $\lambda$ in the denominator visibly shrinks the slope.

## Matrix case

$$L = (y-X\beta)^\top (y-X\beta) + \lambda\,\beta^\top \beta \;\Rightarrow\; \beta = (X^\top X + \lambda I)^{-1} X^\top y$$

(with the intercept's diagonal entry of $I$ set to 0). A bonus: $X^\top X + \lambda I$ is **always invertible** for $\lambda > 0$, so Ridge also fixes multicollinearity.

```python
class MyRidge:
    def __init__(self, alpha=0.1):
        self.alpha = alpha
    def fit(self, X, y):
        X = np.insert(np.asarray(X, float), 0, 1, axis=1)
        I = np.identity(X.shape[1]); I[0, 0] = 0          # don't penalise intercept
        beta = np.linalg.inv(X.T @ X + self.alpha * I) @ X.T @ y
        self.intercept_, self.coef_ = beta[0], beta[1:]
        return self
```

## Geometric view

Ridge is equivalent to minimising the squared error **subject to** $\sum \beta_j^2 \le t$ — a circle (sphere) around the origin. The solution is where the error ellipses first touch the circle.

KEY: Closed form: β = (XᵀX + λI)⁻¹Xᵀy.
KEY: The +λI also makes the matrix invertible.

@page v=65 viz=gd title="Ridge regression part 3: gradient descent" vp={"mode":"batch"}
cap: The same descent, now on a loss that includes the L2 penalty — the bowl's centre moves towards the origin.
---
The ridge loss's gradient just adds a term $2\lambda\beta$ (zero for the intercept):

$$\nabla_\beta L = -2X^\top (y - X\beta) + 2\lambda\beta$$

```python
class RidgeGD:
    def __init__(self, lr=0.005, epochs=500, alpha=0.001):
        self.lr, self.epochs, self.alpha = lr, epochs, alpha
    def fit(self, X, y):
        X = np.insert(np.asarray(X, float), 0, 1, axis=1)
        beta = np.zeros(X.shape[1])
        for _ in range(self.epochs):
            grad = X.T @ X @ beta - X.T @ y + self.alpha * np.r_[0, beta[1:]]
            beta -= self.lr * grad
        self.intercept_, self.coef_ = beta[0], beta[1:]
        return self
```

The penalty term works like **weight decay**: each step multiplies the weights by $(1 - 2\eta\lambda)$ before applying the data gradient — the same idea used to regularise neural networks.

In scikit-learn, `SGDRegressor(penalty="l2", alpha=...)` is ridge via stochastic gradient descent, and `Ridge(solver="sag")` / `"saga"` use gradient methods for large datasets.

KEY: Ridge gradient = OLS gradient + 2λβ.
KEY: L2 regularization = weight decay.

@page v=66 viz=regpath title="Ridge regression part 4: five key points" vp={"mode":"ridge"}
cap: Coefficients shrink smoothly and never hit zero; big ones shrink most in absolute terms.
---
1. **Coefficients shrink but never become exactly zero.** Ridge keeps every feature.
2. **Larger coefficients are affected more.** The penalty grows with $\beta^2$, so large weights are pulled hardest.
3. **Bias–variance**: increasing $\lambda$ raises bias and lowers variance. Plot train and test error against $\lambda$ — test error is U-shaped; pick the bottom.
4. **Effect on the loss surface**: the penalty adds a bowl centred at the origin, moving the minimum towards zero and making the surface better-conditioned.
5. **When to use Ridge**: many features that each contribute a little, and **multicollinearity** (correlated features share the weight instead of one exploding positive and another negative).

```python
alphas = np.logspace(-4, 4, 60)
coefs = [Ridge(alpha=a).fit(Xs_tr, y_tr).coef_ for a in alphas]
plt.semilogx(alphas, coefs)          # the "ridge trace"
```

KEY: Ridge shrinks, never zeros out.
KEY: It's the go-to fix for multicollinearity.
KEY: Choose λ where validation error is lowest.

@page v=67 viz=regpath title="Lasso regression" vp={"mode":"lasso"}
cap: Lasso drives the smallest coefficients to exactly zero as λ grows — automatic feature selection.
---
**Lasso** (Least Absolute Shrinkage and Selection Operator) penalises the **absolute values** of the coefficients:

$$L_{lasso} = \sum_i (y_i - \hat y_i)^2 + \lambda \sum_{j} |\beta_j|$$

Like Ridge it shrinks coefficients; unlike Ridge it sets many of them to **exactly zero**. The result is a **sparse** model — built-in feature selection.

```python
from sklearn.linear_model import Lasso, LassoCV
lasso = make_pipeline(StandardScaler(), LassoCV(cv=5, random_state=0)).fit(X_tr, y_tr)
coef = pd.Series(lasso[-1].coef_, index=X_tr.columns)
print(coef[coef != 0])                   # the features Lasso kept
```

## Key points

- Coefficients drop to zero one by one as $\lambda$ grows (see the path plot with `lasso_path`).
- With highly correlated features Lasso tends to keep one and drop the others, somewhat arbitrarily.
- There's no closed form ($|\beta|$ isn't differentiable at 0); scikit-learn uses **coordinate descent**.
- Use Lasso when you suspect only a few features truly matter.

NEW: scikit-learn 1.8 added "gap safe screening" rules that speed up fitting Lasso, ElasticNet and their CV variants — the same code, faster.

KEY: Lasso uses λ·Σ|β| and produces sparse models.
KEY: It doubles as feature selection.

@page v=68 viz=constraint title="Why Lasso creates sparsity" vp={"mode":"lasso"}
cap: The L1 constraint is a diamond. Expanding error ellipses usually touch it first at a corner, where one weight is exactly zero.
---
## The geometric argument

Lasso is equivalent to minimising squared error subject to $|\beta_1| + |\beta_2| \le t$ — a **diamond** with corners on the axes. The error ellipses grow out from the OLS solution until they touch the diamond. Because the diamond has sharp **corners on the axes**, the first contact is very often a corner — where one coefficient is **exactly zero**. Ridge's circle has no corners, so contact happens at a generic point with both weights non-zero.

In higher dimensions the L1 ball has even more corners and edges, so sparsity becomes more likely.

## The algebraic argument

For one feature (standardized), the Lasso solution is a **soft threshold** of the OLS estimate:

$$\beta_{lasso} = \operatorname{sign}(\beta_{ols})\,\max\!\big(|\beta_{ols}| - \tfrac{\lambda}{2},\, 0\big)$$

Any coefficient whose OLS value is smaller than $\lambda/2$ is set to zero. Ridge, by contrast, divides: $\beta_{ridge} = \beta_{ols}/(1+\lambda)$ — smaller, never zero.

Another way to see it: the L1 penalty's gradient has constant size $\lambda$ however small $\beta$ gets, so it keeps pushing all the way to zero; the L2 gradient $2\lambda\beta$ fades as $\beta$ shrinks.

KEY: L1's diamond has corners on the axes; solutions land there → zeros.
KEY: Lasso soft-thresholds; Ridge rescales.

@page v=69 viz=regpath title="ElasticNet regression" vp={"mode":"elastic"}
cap: ElasticNet both shrinks (like Ridge) and zeros out (like Lasso).
---
**ElasticNet** combines both penalties:

$$L = \sum_i (y_i-\hat y_i)^2 + \lambda\Big(\rho \sum_j |\beta_j| + \frac{1-\rho}{2}\sum_j \beta_j^2\Big)$$

In scikit-learn, `alpha` = $\lambda$ and `l1_ratio` = $\rho$: `l1_ratio=1` is Lasso, `0` is Ridge.

## When to use it

- Many features, some irrelevant (Lasso's strength) **and** groups of correlated features (where Lasso picks one arbitrarily; ElasticNet keeps the group together).
- When you're unsure whether Ridge or Lasso is better — tune `l1_ratio`.
- When there are more features than rows ($d > n$): Lasso can select at most $n$ features; ElasticNet can select more.

```python
from sklearn.linear_model import ElasticNetCV
enet = make_pipeline(StandardScaler(),
                     ElasticNetCV(l1_ratio=[0.1, 0.5, 0.7, 0.9, 0.95, 1], cv=5)).fit(X_tr, y_tr)
enet[-1].alpha_, enet[-1].l1_ratio_
```

| | Ridge (L2) | Lasso (L1) | ElasticNet |
|---|---|---|---|
| Zero coefficients | no | yes | yes |
| Correlated features | shares weight | picks one | groups them |
| Closed form | yes | no | no |

KEY: ElasticNet = L1 + L2, controlled by l1_ratio.
KEY: Best when features are many and correlated.
