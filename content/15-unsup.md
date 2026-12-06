@chapter id=unsup n=15 color=#0a5cff title="Clustering, Imbalanced Data & Tuning with Optuna" short="Clustering & practice" viz=kmeans
cap: K-Means alternates between assigning points to the nearest centroid and moving centroids to their cluster's mean.
---
The final line of the playlist: **unsupervised learning** with three clustering algorithms — K-Means (intuition, sklearn, from scratch), agglomerative hierarchical clustering and DBSCAN — then two practical skills every project needs: handling **imbalanced data** and **Bayesian hyperparameter tuning** with Optuna.

@page v=128 viz=kmeans title="K-Means clustering: geometric intuition"
cap: Grey points get coloured by their nearest centroid; centroids then move to the centre of their points — repeat until nothing changes.
---
**Clustering** groups similar points without labels. **K-Means** finds $k$ clusters, each represented by its **centroid** (mean).

## The algorithm (Lloyd's)

1. Choose $k$.
2. Initialise $k$ centroids (randomly, or better with **k-means++**, which spreads them out).
3. **Assign** every point to its nearest centroid.
4. **Update** each centroid to the mean of its assigned points.
5. Repeat 3–4 until assignments stop changing.

It minimises the **within-cluster sum of squares (WCSS, inertia)**:

$$J = \sum_{j=1}^{k}\sum_{x \in C_j} \lVert x - \mu_j \rVert^2$$

## Choosing k

- **Elbow method**: plot WCSS against k; pick the bend where adding clusters stops helping much.
- **Silhouette score** (−1 to 1): how much closer each point is to its own cluster than to the next one — pick k with the highest average.

## Limitations

Must choose k; assumes roughly spherical, similar-size clusters; sensitive to scale (standardize), outliers and initialisation (run several `n_init`). Fails on elongated or ring-shaped clusters — DBSCAN handles those.

KEY: K-Means alternates assign-to-nearest and move-to-mean.
KEY: It minimises inertia (WCSS); pick k with elbow or silhouette.
KEY: Use k-means++ and multiple initialisations.

@page v=129 viz=kmeans title="K-Means in Python: student clustering"
cap: Three clusters emerge in 3D as the centroids converge.
---
The video clusters students by CGPA and IQ to find groups (e.g. high-CGPA/high-IQ, low/low).

```python
import pandas as pd, matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

df = pd.read_csv("student_clustering.csv")
X = StandardScaler().fit_transform(df[["cgpa", "iq"]])

wcss, sil = [], []
for k in range(2, 11):
    km = KMeans(n_clusters=k, n_init="auto", random_state=0).fit(X)
    wcss.append(km.inertia_); sil.append(silhouette_score(X, km.labels_))
plt.plot(range(2, 11), wcss, marker="o")              # look for the elbow

km = KMeans(n_clusters=4, n_init="auto", random_state=0)
df["cluster"] = km.fit_predict(X)
df.groupby("cluster")[["cgpa", "iq"]].mean()           # describe each segment
```

For 3D data, plot with `plotly.express.scatter_3d(df, x=..., y=..., z=..., color="cluster")`.

## Using the clusters

Profile each cluster (means, sizes), name them ("toppers", "struggling"), and act on them — targeted mentoring, marketing segments. `km.predict(new_X)` assigns new students. `MiniBatchKMeans` scales to millions of rows.

KEY: Standardize, sweep k with inertia and silhouette, then fit and profile clusters.
KEY: `n_init="auto"` with k-means++ is the modern default.

@page v=130 viz=kmeans title="K-Means from scratch"
cap: Each iteration: assign colours, then move centroids — the same two lines of maths as the code.
---
```python
import numpy as np

class MyKMeans:
    def __init__(self, k=3, max_iter=100, seed=0):
        self.k, self.max_iter, self.rng = k, max_iter, np.random.default_rng(seed)
    def fit_predict(self, X):
        X = np.asarray(X, float)
        self.centroids = X[self.rng.choice(len(X), self.k, replace=False)]
        for _ in range(self.max_iter):
            labels = self.assign(X)
            new = np.array([X[labels == j].mean(axis=0) if np.any(labels == j) else self.centroids[j]
                            for j in range(self.k)])
            if np.allclose(new, self.centroids):
                break
            self.centroids = new
        return labels
    def assign(self, X):
        d = np.linalg.norm(X[:, None, :] - self.centroids[None, :, :], axis=2)   # n × k distances
        return d.argmin(axis=1)

labels = MyKMeans(k=4).fit_predict(X)
```

Broadcasting computes all point–centroid distances in one line. Empty clusters (no points assigned) keep their old centroid here; sklearn re-seeds them.

Adding k-means++ initialisation: pick the first centroid at random, then each next one with probability proportional to its squared distance from the nearest already chosen centroid.

KEY: Two steps in a loop: argmin of distances, then mean per cluster.
KEY: Stop when centroids stop moving.

@page v=131 viz=dendro title="Agglomerative hierarchical clustering"
cap: Points merge pair by pair; the dendrogram on the right records each merge and its distance.
---
**Agglomerative clustering** builds a hierarchy bottom-up:

1. Start with every point as its own cluster.
2. Compute distances between all clusters.
3. Merge the two **closest** clusters.
4. Repeat until one cluster remains.

The history is drawn as a **dendrogram**. Cut it horizontally at a chosen height to get clusters — a good cut crosses the longest vertical lines (largest jump in merge distance).

## Linkage: distance between clusters

| Linkage | Distance | Behaviour |
|---|---|---|
| Single | closest pair of points | finds chains/odd shapes; sensitive to noise |
| Complete | farthest pair | compact clusters; sensitive to outliers |
| Average | mean of all pairs | a balance |
| Ward | increase in within-cluster variance | compact, similar-size clusters (default) |

```python
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering

Z = linkage(X, method="ward")
dendrogram(Z, truncate_mode="lastp", p=20)

agg = AgglomerativeClustering(n_clusters=4, linkage="ward")
labels = agg.fit_predict(X)
```

No need to choose k in advance, and the dendrogram is informative. But memory and time grow at least quadratically with $n$ — impractical beyond tens of thousands of points.

KEY: Merge closest clusters repeatedly; read the dendrogram.
KEY: Linkage (single, complete, average, Ward) defines "closest".

@page v=132 viz=dbscan title="DBSCAN: density-based clustering"
cap: Clusters grow outward from dense core points through ε-neighbourhoods; isolated points stay grey as noise.
---
**DBSCAN** defines clusters as **dense regions** separated by sparse ones. Two parameters:

- **eps (ε)**: neighbourhood radius.
- **min_samples**: points needed within ε to be dense.

## Point types

- **Core point**: has at least `min_samples` points (itself included) within ε.
- **Border point**: within ε of a core point but not core itself.
- **Noise point**: neither — labelled −1.

## Algorithm

Pick an unvisited core point, start a cluster, and add every point **density-reachable** from it (neighbours of neighbours of core points). Repeat for remaining core points. Whatever's left is noise.

```python
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors
from sklearn.datasets import make_moons

X, _ = make_moons(n_samples=400, noise=0.07, random_state=0)
# choose eps: sorted distance to the min_samples-th neighbour; look for the knee
d, _ = NearestNeighbors(n_neighbors=5).fit(X).kneighbors(X)
plt.plot(np.sort(d[:, -1]))
labels = DBSCAN(eps=0.2, min_samples=5).fit_predict(X)
```

## Strengths and weaknesses

Finds **arbitrary shapes** (moons, rings), no k needed, flags outliers as noise. Struggles when clusters have **very different densities** (one ε doesn't fit all), in high dimensions, and is sensitive to ε. **HDBSCAN** (`sklearn.cluster.HDBSCAN`) handles varying densities and removes ε.

KEY: Clusters = dense regions grown from core points; sparse points = noise.
KEY: Tune eps with a k-distance plot; try HDBSCAN for varying densities.

@page v=133 viz=smote title="Imbalanced data: undersampling, oversampling, SMOTE"
cap: SMOTE creates synthetic minority points (amber) on the lines between real minority neighbours.
---
In fraud, disease or churn data the positive class may be 1% or less. Models then favour the majority and **accuracy lies** (Line 9).

## Fix the evaluation first

Use precision, recall, F1, PR-AUC; stratified splits (`stratify=y`, `StratifiedKFold`).

## Resampling (training data only!)

- **Random undersampling**: drop majority rows. Fast; throws away information.
- **Random oversampling**: duplicate minority rows. Keeps all data; risks overfitting to duplicates.
- **SMOTE** (Synthetic Minority Over-sampling Technique): for a minority point, pick one of its k nearest minority neighbours and create a new point at a random position on the line between them:
$$x_{new} = x_i + \lambda\,(x_{nn} - x_i), \quad \lambda \sim U(0,1)$$
- Variants: Borderline-SMOTE, ADASYN, SMOTE-NC (categorical), SMOTE + Tomek links / ENN (clean overlap).

```python
# pip install imbalanced-learn
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.pipeline import Pipeline as ImbPipeline

pipe = ImbPipeline([("scale", StandardScaler()),
                    ("smote", SMOTE(k_neighbors=5, random_state=0)),
                    ("model", LogisticRegression(max_iter=1000))])
cross_val_score(pipe, X, y, cv=StratifiedKFold(5), scoring="f1").mean()
```

The imblearn pipeline applies SMOTE **only when fitting**, so validation folds stay untouched — resampling before splitting leaks synthetic copies into the test set.

## Alternatives without resampling

`class_weight="balanced"` (most sklearn classifiers), `scale_pos_weight` (XGBoost), and **moving the decision threshold** (`TunedThresholdClassifierCV`) often work as well as SMOTE, with less complexity.

KEY: Evaluate with recall/precision/F1/PR-AUC, not accuracy.
KEY: SMOTE interpolates between minority neighbours; resample inside the pipeline only.
KEY: Class weights and threshold tuning are strong simple alternatives.

@page v=134 viz=search title="Hyperparameter tuning with Optuna (Bayesian optimisation)" vp={"mode":"bayes"}
cap: Random exploration first, then trials cluster around the best region — the signature of Bayesian optimisation.
---
Grid and random search ignore what they've already learned. **Bayesian optimisation** builds a model of "hyperparameters → score" from past trials and uses it to choose the next, promising trial.

## Optuna's approach

- **Define-by-run**: the search space is written as ordinary Python inside an objective function, so it can be conditional (choose the model, then its parameters).
- **TPE sampler** (Tree-structured Parzen Estimator, default): splits past trials into good and bad, models each density, and samples where good/bad is highest.
- **Pruning**: stops unpromising trials early using intermediate scores.

```python
# pip install optuna
import optuna
from sklearn.model_selection import cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

def objective(trial):
    name = trial.suggest_categorical("model", ["rf", "svc"])
    if name == "rf":
        model = RandomForestClassifier(
            n_estimators=trial.suggest_int("n_estimators", 100, 800),
            max_depth=trial.suggest_int("max_depth", 3, 30),
            max_features=trial.suggest_float("max_features", 0.1, 1.0),
            n_jobs=-1, random_state=0)
    else:
        model = make_pipeline(StandardScaler(), SVC(
            C=trial.suggest_float("C", 1e-3, 1e3, log=True),
            gamma=trial.suggest_float("gamma", 1e-4, 1e1, log=True)))
    return cross_val_score(model, X_tr, y_tr, cv=5, scoring="accuracy").mean()

study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=0))
study.optimize(objective, n_trials=100)
study.best_params, study.best_value

optuna.visualization.plot_optimization_history(study)
optuna.visualization.plot_param_importances(study)
```

Store studies in a database (`storage="sqlite:///study.db"`) to resume and run in parallel, and inspect them with `optuna-dashboard`.

NEW: **Optuna 5** was released in September 2026 (5.1 in November): it changes TPE defaults, moves constrained optimisation into the core Trial API, makes PED-ANOVA the default importance evaluator and promotes `GPSampler` to stable. Record your Optuna version and sampler settings with results for reproducibility.

KEY: Bayesian optimisation learns from past trials to pick the next one.
KEY: Optuna: objective function + suggest_* + study.optimize; TPE by default.
KEY: Prune bad trials early and persist studies to resume.
