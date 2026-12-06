@chapter id=dim n=5 color=#00a3b4 title="Dimensionality Reduction" short="Dimensionality" viz=pca
cap: A 3D cloud of points is mostly flat; PCA finds the plane it lives on.
---
More features are not always better. As dimensions grow, data becomes sparse and distances lose meaning — the **curse of dimensionality**. This line explains the problem and the classic fix: **Principal Component Analysis (PCA)**, from geometric intuition to eigenvectors to code on the MNIST digits.

@page v=46 viz=curse title="The curse of dimensionality"
cap: The same 25 points fill a line, scatter across a square, and nearly vanish inside a cube.
---
Each new feature adds a dimension, and the "volume" of the feature space grows **exponentially**. A fixed number of samples becomes ever sparser.

## Symptoms

- **Sparsity**: to keep the same density, the data needed grows exponentially with dimensions.
- **Distances concentrate**: in high dimensions, the nearest and farthest neighbours are almost equally far away, so KNN, K-Means and SVMs lose their footing.
- **Overfitting**: with many features and few rows, a model can always find a spurious pattern.
- **Cost**: more memory, slower training.

Performance typically rises as you add informative features, peaks, then falls as noise dimensions pile up (the *Hughes phenomenon*).

## Two cures

1. **Feature selection** — keep a subset of the original columns: filter methods (correlation, chi², mutual information), wrapper methods (recursive feature elimination), embedded methods (Lasso, tree importances).
2. **Feature extraction** — build a smaller set of *new* features: PCA (linear), LDA (supervised), t-SNE and UMAP (non-linear, for visualisation).

KEY: Data gets sparse and distances lose meaning as dimensions grow.
KEY: Fix with feature selection or feature extraction (PCA).

@page v=47 viz=pca title="PCA part 1: geometric intuition"
cap: The red arrow (PC1) points along the direction of greatest spread; amber (PC2) is perpendicular. Then every point is projected onto their plane.
---
**PCA** finds new axes — **principal components** — along which the data varies the most, then keeps only the top few. It's an unsupervised, linear feature-extraction method.

## The intuition

Imagine features "number of rooms" and "number of washrooms" for houses: they're strongly correlated, so the points lie near a diagonal line. Projecting onto that line keeps almost all the information in one number. PCA finds such directions automatically.

## Why maximise variance?

Projection squashes points together. The direction where the projected points are **most spread out** preserves the most information about differences between samples. PC1 is that direction; PC2 is the best direction **perpendicular** to PC1; and so on.

## Benefits

- Fewer features → faster training, less overfitting.
- **Visualisation**: compress 784 pixel features to 2 or 3 and plot them.
- Removes correlation (components are uncorrelated).

## Costs

Components are mixtures of original features, so they're harder to interpret. PCA captures linear structure only, and it's sensitive to scale — **standardize first**.

KEY: PCA rotates the axes to align with the directions of maximum variance.
KEY: Keep the top components, drop the rest.
KEY: Standardize features before PCA.

@page v=48 viz=pca title="PCA part 2: problem formulation and solution"
cap: The arrows are eigenvectors of the covariance matrix, scaled by their eigenvalues.
---
## Variance along a direction

Centre the data (subtract the mean). For a unit vector $u$, each point $x_i$ projects to $u^\top x_i$. The variance of these projections is

$$\frac{1}{n}\sum_i (u^\top x_i)^2 = u^\top \Big(\frac{1}{n}\sum_i x_i x_i^\top\Big) u = u^\top \Sigma\, u$$

where $\Sigma$ is the **covariance matrix**.

## The optimisation

$$\max_{u}\; u^\top \Sigma u \quad \text{subject to } u^\top u = 1$$

With a Lagrange multiplier: $\Sigma u = \lambda u$. So the best directions are the **eigenvectors** of $\Sigma$, and the variance along each is its **eigenvalue** $\lambda$.

## Step by step

1. Standardize the data.
2. Compute the $d \times d$ covariance matrix $\Sigma$.
3. Find its eigenvalues and eigenvectors; sort by eigenvalue, descending.
4. Take the top $k$ eigenvectors as columns of $W$ ($d \times k$).
5. Transform: $Z = X W$ ($n \times k$).

The **explained variance ratio** of component $j$ is $\lambda_j / \sum_i \lambda_i$.

```python
import numpy as np
Xc = (X - X.mean(0)) / X.std(0)
cov = np.cov(Xc, rowvar=False)
vals, vecs = np.linalg.eigh(cov)                 # symmetric → eigh
order = np.argsort(vals)[::-1]
vals, vecs = vals[order], vecs[:, order]
Z = Xc @ vecs[:, :2]                             # project to 2D
print(vals / vals.sum())                         # explained variance ratio
```

KEY: Principal components are eigenvectors of the covariance matrix.
KEY: Eigenvalues are the variance captured; their ratios guide how many to keep.

@page v=49 viz=pca title="PCA part 3: code and visualisation on MNIST"
cap: Projection onto the first two components: a 3D cloud collapses to the plane that keeps 90%+ of its variance.
---
MNIST digits have 784 features (28×28 pixels). PCA can shrink them dramatically while keeping accuracy.

```python
from sklearn.datasets import fetch_openml
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
import numpy as np, matplotlib.pyplot as plt

X, y = fetch_openml("mnist_784", version=1, return_X_y=True, as_frame=False)
X_tr, X_te, y_tr, y_te = train_test_split(X[:20000], y[:20000], test_size=0.2, random_state=42)

pca = PCA().fit(StandardScaler().fit_transform(X_tr))
plt.plot(np.cumsum(pca.explained_variance_ratio_))       # how many components for 90%?

model = make_pipeline(StandardScaler(), PCA(n_components=0.90), KNeighborsClassifier())
model.fit(X_tr, y_tr)
print(model.score(X_te, y_te), model[1].n_components_)
```

`n_components=0.90` keeps as many components as needed for 90% of the variance — often ~200 of 784 for MNIST, with similar accuracy and much faster KNN.

## Visualise

```python
Z = PCA(n_components=2).fit_transform(StandardScaler().fit_transform(X_tr))
plt.scatter(Z[:, 0], Z[:, 1], c=y_tr.astype(int), s=2, cmap="tab10")
```

The 2D plot shows clusters for some digits (0s and 1s separate well) and overlap for others — PCA is linear, so non-linear methods like t-SNE or UMAP separate digits better for plotting.

## Choosing k

Use the **elbow** of the cumulative explained-variance curve, a variance target (90–95%), or tune `n_components` as a hyperparameter with cross-validation.

KEY: `PCA(n_components=0.9)` keeps 90% of variance automatically.
KEY: Plot cumulative explained variance to choose k.
KEY: For pretty 2D plots of complex data, t-SNE/UMAP beat PCA.
