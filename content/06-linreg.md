@chapter id=linreg n=6 color=#e5007d title="Linear Regression" short="Linear regression" viz=fitline
cap: The best-fit line minimises the squared lengths of the red residuals.
---
Linear regression is the first supervised algorithm and the foundation for much of what follows: loss functions, closed-form solutions, gradients, evaluation metrics and regularisation all appear here first. You'll build it from scratch in one and many dimensions and learn when its assumptions hold.

@page v=50 viz=fitline title="Simple linear regression: intuition and code"
cap: Predicting package from CGPA: the line settles where the residuals (red) are smallest overall.
---
**Simple linear regression** models one target $y$ with one input $x$ using a straight line:

$$\hat y = m x + b$$

$m$ is the slope (how much $y$ rises per unit of $x$) and $b$ the intercept. In the video's dataset, $x$ is a student's CGPA and $y$ the placement package.

The "best" line is the one whose predictions are closest to the actual values — measured by the sum of squared errors (next stop).

```python
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

df = pd.read_csv("placement.csv")
X, y = df[["cgpa"]], df["package"]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=2)

lr = LinearRegression().fit(X_tr, y_tr)
lr.coef_, lr.intercept_            # m, b
lr.predict(pd.DataFrame({"cgpa": [8.58]}))
```

Interpretation: if $m = 0.56$, each extra CGPA point predicts 0.56 LPA more package. The data is never perfectly on a line — the leftover scatter is noise or features we don't have.

KEY: Simple linear regression fits ŷ = mx + b.
KEY: The slope is the change in y per unit change in x.

@page v=51 viz=fitline title="Simple linear regression: maths from scratch"
cap: As m and b change, the sum of squared errors (SSE) falls to its minimum.
---
## The loss

$$E(m,b) = \sum_{i=1}^{n} (y_i - m x_i - b)^2$$

Squaring makes errors positive, punishes big errors more, and gives a smooth, bowl-shaped function with a single minimum.

## Minimise it

Set the partial derivatives to zero.

$$\frac{\partial E}{\partial b} = -2\sum (y_i - m x_i - b) = 0 \;\Rightarrow\; b = \bar y - m \bar x$$

$$\frac{\partial E}{\partial m} = -2\sum x_i (y_i - m x_i - b) = 0 \;\Rightarrow\; m = \frac{\sum (x_i-\bar x)(y_i-\bar y)}{\sum (x_i-\bar x)^2}$$

This is the **ordinary least squares (OLS)** closed-form solution.

```python
import numpy as np
class MySLR:
    def fit(self, x, y):
        xm, ym = x.mean(), y.mean()
        self.m = ((x - xm) * (y - ym)).sum() / ((x - xm) ** 2).sum()
        self.b = ym - self.m * xm
        return self
    def predict(self, x):
        return self.m * x + self.b

model = MySLR().fit(X_tr["cgpa"].to_numpy(), y_tr.to_numpy())
print(model.m, model.b)       # matches sklearn's coef_ and intercept_
```

KEY: OLS minimises the sum of squared errors.
KEY: b = ȳ − m·x̄; m = cov(x, y) / var(x).

@page v=52 viz=fitline title="Regression metrics: MAE, MSE, RMSE, R², adjusted R²" vp={"metric":true}
cap: The error metrics update live as the line fits.
---
| Metric | Formula | Notes |
|---|---|---|
| **MAE** | $\frac1n\sum \lvert y_i-\hat y_i\rvert$ | Same units as y; robust to outliers; not differentiable at 0 |
| **MSE** | $\frac1n\sum (y_i-\hat y_i)^2$ | Squared units; punishes large errors; differentiable (used as a loss) |
| **RMSE** | $\sqrt{\text{MSE}}$ | Back in y's units; still outlier-sensitive |
| **R²** | $1-\frac{SS_{res}}{SS_{tot}}$ | Share of variance explained vs predicting the mean |
| **Adjusted R²** | $1-\frac{(1-R^2)(n-1)}{n-k-1}$ | Penalises useless extra features |

## Reading R²

$SS_{tot} = \sum (y_i-\bar y)^2$ is the error of always predicting the mean. $R^2 = 0.8$ means the model explains 80% of the variance in $y$. It can be negative on test data if the model is worse than the mean.

## Why adjusted R²

Adding any feature — even random noise — never lowers R² on training data. Adjusted R² goes **down** when a new feature doesn't add enough, where $n$ = rows and $k$ = features.

```python
from sklearn.metrics import mean_absolute_error, mean_squared_error, root_mean_squared_error, r2_score
y_pred = lr.predict(X_te)
mae = mean_absolute_error(y_te, y_pred)
rmse = root_mean_squared_error(y_te, y_pred)
r2 = r2_score(y_te, y_pred)
n, k = X_te.shape
adj_r2 = 1 - (1 - r2) * (n - 1) / (n - k - 1)
```

NEW: Use `root_mean_squared_error` — the old `mean_squared_error(..., squared=False)` option was removed in scikit-learn 1.6.

KEY: MAE is robust, MSE/RMSE punish big errors, R² is relative to the mean baseline.
KEY: Adjusted R² penalises features that don't help.

@page v=53 viz=plane title="Multiple linear regression: geometric intuition and code"
cap: With two inputs the model is a plane; residuals are vertical distances from points to the plane.
---
With several inputs, the line becomes a **plane** (2 features) or **hyperplane** ($d$ features):

$$\hat y = \beta_0 + \beta_1 x_1 + \beta_2 x_2 + \dots + \beta_d x_d$$

Each $\beta_j$ is the expected change in $y$ for a one-unit change in $x_j$ **holding the other features fixed**.

```python
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

X, y = load_diabetes(return_X_y=True, as_frame=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=2)
reg = LinearRegression().fit(X_tr, y_tr)
print(r2_score(y_te, reg.predict(X_te)))
pd.Series(reg.coef_, index=X.columns).sort_values()
```

To compare coefficient sizes across features, standardize first — otherwise each $\beta$ is in different units.

KEY: Multiple regression fits a hyperplane with one coefficient per feature.
KEY: Coefficients are "all else equal" effects; standardize to compare them.

@page v=54 viz=plane title="Multiple linear regression: matrix formulation"
cap: The same plane, solved in one step with the normal equation.
---
Stack the data into a matrix $X$ ($n \times (d+1)$, with a column of 1s for the intercept), targets $y$ ($n \times 1$), and coefficients $\beta$.

$$\hat y = X\beta, \qquad E(\beta) = (y - X\beta)^\top (y - X\beta)$$

Expand and differentiate:

$$E = y^\top y - 2\beta^\top X^\top y + \beta^\top X^\top X \beta, \qquad \frac{\partial E}{\partial \beta} = -2X^\top y + 2X^\top X\beta = 0$$

giving the **normal equation**:

$$\beta = (X^\top X)^{-1} X^\top y$$

## The catch

Inverting $X^\top X$ costs about $O(d^3)$ — fine for tens or hundreds of features, slow for many thousands. It also fails when features are perfectly collinear ($X^\top X$ not invertible). That's why we need **gradient descent** (Line 7) and **regularisation** (Line 8). In practice, libraries use stable decompositions (QR or SVD) rather than an explicit inverse.

KEY: Matrix form: β = (XᵀX)⁻¹Xᵀy — the normal equation.
KEY: It's O(d³) and breaks under perfect collinearity.

@page v=55 viz=plane title="Multiple linear regression: code from scratch"
cap: Our own class reproduces scikit-learn's plane exactly.
---
```python
import numpy as np

class MyLR:
    def fit(self, X, y):
        X = np.insert(np.asarray(X, float), 0, 1, axis=1)     # add bias column
        beta = np.linalg.pinv(X.T @ X) @ X.T @ y            # normal equation (pinv is safer)
        self.intercept_, self.coef_ = beta[0], beta[1:]
        return self
    def predict(self, X):
        return np.asarray(X) @ self.coef_ + self.intercept_

mine = MyLR().fit(X_tr, y_tr)
print(r2_score(y_te, mine.predict(X_te)))      # identical to sklearn
np.allclose(mine.coef_, reg.coef_)             # True
```

`np.linalg.pinv` (pseudo-inverse) handles near-singular matrices; `np.linalg.lstsq(X, y)` is the numerically preferred one-liner.

Writing algorithms from scratch once is the best way to really understand them — and to trust library output afterwards.

KEY: Add a bias column, apply the normal equation, split intercept and coefficients.
KEY: Use pinv or lstsq for numerical stability.

@page v=56 viz=fitline title="Assumptions of linear regression"
cap: Residuals (red) should look like random noise around the line — no pattern, constant spread.
---
OLS gives trustworthy coefficients, standard errors and p-values only if these hold.

1. **Linearity** — the relationship between each feature and $y$ is linear. *Check*: scatter plots; residuals vs predictions with no curve. *Fix*: transform features, add polynomial terms.
2. **No (severe) multicollinearity** — features aren't strongly linearly dependent. *Check*: correlation matrix, **VIF** (variance inflation factor) > 5–10 is a red flag. *Fix*: drop or combine features, use Ridge.
3. **Normality of residuals** — errors are roughly normal. *Check*: histogram/KDE and Q-Q plot of residuals.
4. **Homoscedasticity** — residuals have constant variance across predictions. *Check*: residuals vs predicted shouldn't fan out. *Fix*: log-transform $y$, weighted least squares.
5. **No autocorrelation of errors** — residuals are independent (matters for time series). *Check*: plot residuals in order; Durbin–Watson ≈ 2.

```python
from statsmodels.stats.outliers_influence import variance_inflation_factor
vif = pd.Series([variance_inflation_factor(X_tr.values, i) for i in range(X_tr.shape[1])], index=X_tr.columns)

resid = y_te - reg.predict(X_te)
sns.scatterplot(x=reg.predict(X_te), y=resid)       # homoscedasticity / linearity
import scipy.stats as st; st.probplot(resid, plot=plt)  # normality
```

For pure prediction, mild violations matter less; for **interpreting coefficients**, they matter a lot.

KEY: Linearity, low multicollinearity, normal residuals, constant variance, independent errors.
KEY: Diagnose with residual plots, Q-Q plots and VIF.
