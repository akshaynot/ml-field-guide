@chapter id=found n=1 color=#e6261f title="Foundations of Machine Learning" short="Foundations" viz=venn
cap: Artificial Intelligence contains Machine Learning, which contains Deep Learning.
---
Before any algorithm, you need the vocabulary and the map: what "learning" means for a computer, the main families of ML, how ML projects actually run from idea to production, who does what in a data team, and how to set up your tools. This line ends with a complete toy project and a framework for framing any new problem.

@page v=1 viz=learn title="What is Machine Learning?"
cap: The amber line starts as a guess and improves by reducing its error on the blue points — that is learning from data.
---
**Machine learning** is a way of building software where, instead of writing the rules yourself, you give the computer examples and let it *find* the rules. Arthur Samuel's classic definition: a field of study that gives computers the ability to learn without being explicitly programmed. Tom Mitchell's more precise version: a program learns from experience **E** with respect to a task **T** and a performance measure **P** if its performance on T, measured by P, improves with E.

## Explicit programming vs learning

Think of an email spam filter. The traditional approach is a hand-written list of rules: *if the subject contains "FREE!!!" then spam*. Spammers change their wording, and you rewrite rules forever. The ML approach: collect thousands of emails labelled spam / not spam, let an algorithm discover which patterns separate them, and simply retrain when spammers adapt.

| | Traditional programming | Machine learning |
|---|---|---|
| Input | Data + rules | Data + answers |
| Output | Answers | Rules (a model) |
| Adapting | Rewrite code | Retrain on new data |

## When ML is the right tool

- The rules are too many or too subtle to write down (image recognition, speech).
- The rules keep changing (fraud, spam, prices).
- You want to discover patterns humans have not noticed (data mining).

## Why now?

Three things came together: huge amounts of data, cheap compute (GPUs and the cloud), and mature open-source libraries such as scikit-learn, XGBoost and PyTorch. The same reasons make ML skills in demand across industries.

KEY: ML learns a mapping from examples instead of following hand-written rules.
KEY: You need a task, a measure of performance, and experience (data).
KEY: Use ML when rules are complex, changing, or unknown.

@page v=2 viz=venn title="AI vs ML vs DL"
cap: The three fields are nested. Deep learning is a subset of machine learning, which is a subset of AI.
---
**Artificial Intelligence (AI)** is the broadest goal: machines that behave intelligently. It includes old-school *symbolic AI* — expert systems built from hand-written if-then knowledge — which works well in narrow domains but breaks when the world is messy.

**Machine Learning (ML)** is the part of AI that learns from data. Classic ML algorithms (linear models, trees, SVMs, ensembles) are *statistical*: they rely on features that a person designs. Turning raw data into good features — **feature engineering** — is a big part of the job, which is why four lines of this course are about data.

**Deep Learning (DL)** is the part of ML that uses neural networks with many layers. Its key advantage: it learns the features itself. Feed raw pixels, audio or text, and early layers learn edges or sounds, later layers learn objects or meaning.

## When to choose which

| | Classic ML | Deep Learning |
|---|---|---|
| Data needed | Hundreds to millions of rows | Usually large amounts |
| Hardware | A laptop CPU | Often GPUs |
| Features | Hand-engineered | Learned automatically |
| Interpretability | Often good | Usually low |
| Best at | Tabular / spreadsheet data | Images, audio, text |

On structured, spreadsheet-like data, gradient-boosted trees (Line 14) still match or beat deep learning in most benchmarks — which is why this course focuses on classic ML.

NEW: Large language models and generative AI are deep learning at very large scale. They sit inside the same nested picture: AI ⊃ ML ⊃ DL ⊃ foundation models.

KEY: AI ⊃ ML ⊃ DL.
KEY: Classic ML needs engineered features; deep learning learns them.
KEY: For tabular data, classic ML (especially boosted trees) is the strong default.

@page v=3 viz=types title="Types of Machine Learning"
cap: Four panels: labelled data with a boundary (supervised), grey points that resolve into groups (unsupervised), a few labels spreading (semi-supervised), and an agent finding a goal (reinforcement).
---
ML is usually split by **how much supervision** the algorithm receives.

## 1. Supervised learning

Every training row has an input $X$ and the correct output $y$. The model learns $f(X) \approx y$.
- **Regression**: $y$ is a number (house price, salary package).
- **Classification**: $y$ is a category (spam/ham, placed/not placed, digit 0–9).

## 2. Unsupervised learning

Only $X$, no labels. The algorithm finds structure.
- **Clustering**: group similar customers (K-Means, DBSCAN — Line 15).
- **Dimensionality reduction**: compress many columns into a few (PCA — Line 5).
- **Anomaly detection**: flag unusual transactions.
- **Association rules**: "people who buy bread also buy butter".

## 3. Semi-supervised learning

A few labelled rows and many unlabelled ones — typical when labelling is expensive. Photo apps do this: you name a face once and it labels the rest of your gallery.

## 4. Reinforcement learning

An **agent** acts in an **environment**, receives **rewards** or penalties, and learns a **policy** that maximises long-term reward. Used in robotics, games (AlphaGo) and to fine-tune large language models (RLHF).

NEW: Self-supervised learning — where labels are created from the data itself, like predicting the next word — powers today's foundation models. It is a form of unsupervised learning at scale.

KEY: Supervised = inputs with answers; split into regression and classification.
KEY: Unsupervised = find structure without answers.
KEY: Semi-supervised mixes both; reinforcement learns from rewards.

@page v=4 viz=stream title="Batch (offline) learning" vp={"mode":"batch"}
cap: A whole batch of data arrives, the model is trained once on all of it, then deployed. New data waits for the next retrain.
---
In **batch learning** (also called *offline learning*) the model is trained on **all available data at once**, then deployed and used without learning further. To include new data, you retrain from scratch — weekly or monthly — and replace the old model.

## The workflow

1. Collect a dataset.
2. Train and evaluate offline.
3. Deploy the frozen model to a server.
4. Periodically retrain on old + new data and redeploy.

## Problems

- **Staleness**: the world changes (new slang, new fraud tricks) but the model does not, until the next retrain. This is called *concept drift*.
- **Compute and storage**: retraining on everything gets expensive as data grows.
- **Unsuitable for fast-changing domains**, like stock trading or news recommendation.
- **Hard on devices** with little memory, which can't store the full dataset.

## When it's fine

Most business ML: credit scoring, churn models, demand forecasting. A scheduled retrain (with tools such as Airflow or a cloud scheduler) is simple and reliable.

KEY: Batch = train once on everything, deploy, retrain periodically.
KEY: Simple and robust, but models go stale between retrains.

@page v=5 viz=stream title="Online learning" vp={"mode":"online"}
cap: Points stream in one at a time; the model glows as it updates on each one.
---
In **online learning** the model is updated **incrementally** as data arrives — one row or a small mini-batch at a time — while it is running in production.

## When to use it

- Data arrives as a continuous stream (clicks, sensor readings, trades).
- Patterns change quickly (concept drift).
- Data is too large to fit in memory at once (*out-of-core learning*).
- Cost matters: you never retrain from scratch.

## The learning rate matters

How strongly each new point changes the model is controlled by a **learning rate**. High: the model adapts fast but forgets old patterns and reacts to noise. Low: stable, but slow to adapt.

## Risks

Bad data flows straight into the model: a sensor fault or a bot attack can corrupt it quickly. You need monitoring, anomaly detection on inputs, and the ability to roll back to an earlier version.

## Tools

In scikit-learn, estimators with `partial_fit` support incremental learning: `SGDClassifier`, `SGDRegressor`, `MultinomialNB`, `MiniBatchKMeans`, `PassiveAggressiveClassifier`. The **River** library is built specifically for online ML.

```python
from sklearn.linear_model import SGDClassifier
clf = SGDClassifier(loss="log_loss")
for X_batch, y_batch in stream():          # your data generator
    clf.partial_fit(X_batch, y_batch, classes=[0, 1])
```

KEY: Online learning updates the model continuously with `partial_fit`.
KEY: Great for streams and drift; needs monitoring and rollback.

@page v=6 viz=knn title="Instance-based vs model-based learning" vp={"k":5}
cap: Instance-based learning: to classify the white point, look up its nearest stored neighbours and take a vote.
---
Another way to classify ML systems is by **how they generalise** to new data.

## Instance-based (lazy) learning

The system **memorises** the training data. To predict a new point, it compares it to stored examples using a similarity measure. **K-Nearest Neighbours** is the classic example: find the k closest training points and vote.

- Training is instant (just store the data).
- Prediction is slow and memory-hungry — every query scans the data.
- No explicit model of the pattern.

## Model-based (eager) learning

The system **builds a model** — a set of parameters — from the training data, then throws the data away. Linear regression learns a slope and intercept; a decision tree learns a set of splits.

- Training takes effort.
- Prediction is fast and the model is small.
- The model summarises the pattern, often interpretably.

| | Instance-based | Model-based |
|---|---|---|
| Stores | Training data | Parameters |
| Training | Fast | Slower |
| Prediction | Slow | Fast |
| Example | KNN | Linear/logistic regression, trees |

KEY: Instance-based = memorise and compare (KNN).
KEY: Model-based = learn parameters, discard data (most algorithms).

@page v=7 viz=cycle title="Challenges in Machine Learning" vp={"mode":"challenges","center":"What can go wrong"}
cap: The common failure points of real ML projects arranged in a ring.
---
Most ML failures are not caused by the algorithm. They come from the data and the process.

1. **Data collection** — getting data is hard: APIs, scraping, logs, buying datasets, labelling.
2. **Insufficient data** — the famous "unreasonable effectiveness of data": with enough examples, simple algorithms often catch up with clever ones.
3. **Non-representative data** — *sampling bias*. A model trained on city customers fails in villages. Sampling noise and selection bias both hurt.
4. **Poor-quality data** — missing values, outliers, typos, duplicates. Cleaning takes much of a data scientist's time (Lines 2–4).
5. **Irrelevant features** — garbage in, garbage out. Feature selection and engineering fix this.
6. **Overfitting** — the model memorises noise and fails on new data. Fix with more data, simpler models, regularisation (Line 8).
7. **Underfitting** — the model is too simple to capture the pattern. Fix with richer features or more flexible models.
8. **Software integration and deployment** — a notebook is not a product. Packaging, APIs, monitoring.
9. **Offline learning / model drift** — models go stale.
10. **Cost** — compute, storage, labelling and people.

KEY: Data problems (quantity, quality, representativeness) dominate.
KEY: Overfitting and underfitting are the two model-side failures to watch.
KEY: Deployment and maintenance are part of the job, not an afterthought.

@page v=8 viz=cycle title="Applications of Machine Learning" vp={"mode":"apps","center":"ML in industry"}
cap: Industries where ML creates value, orbiting the core idea: learn from data, act on predictions.
---
ML is used wherever there are data and decisions.

- **Retail & e-commerce** — product recommendations, demand forecasting, dynamic pricing, customer segmentation for marketing.
- **Banking & finance** — credit scoring, fraud detection on card transactions, algorithmic trading, loan default prediction.
- **Transport** — ride-hailing ETA and surge pricing, route optimisation, self-driving perception.
- **Manufacturing** — predictive maintenance (predict which machine will fail before it does), visual quality inspection.
- **Healthcare** — medical image analysis, risk prediction, drug discovery.
- **Consumer internet** — feed ranking, spam filtering, search, ads click-through prediction, content moderation.
- **Agriculture** — crop yield prediction, disease detection from leaf photos.
- **Search & language** — translation, voice assistants, chat assistants.

A useful habit: whenever you use an app, ask *what is being predicted here, from which data, and how would I measure whether it's right?* That question is the core of framing an ML problem (stop 14).

KEY: Recommendations, fraud, forecasting and maintenance are the classic money-makers.
KEY: Every application = a prediction + data + a metric.

@page v=9 viz=cycle title="The ML development life cycle (MLDLC)" vp={"mode":"mldlc","center":"MLDLC"}
cap: The life cycle is a loop: a pulse travels round the ten stages, and production monitoring feeds back into the start.
---
Building an ML product is a cycle, not a straight line.

1. **Frame the problem** — business goal, type of ML, metric, constraints (stop 14).
2. **Gather data** — CSV, databases, APIs, scraping (Line 2).
3. **Data preprocessing** — remove duplicates, fix types, handle missing values and outliers, scale.
4. **Exploratory data analysis (EDA)** — univariate, bivariate, multivariate analysis to understand the data.
5. **Feature engineering & selection** — create, transform, encode and choose features (Lines 3–5).
6. **Model training, evaluation & selection** — try several algorithms, cross-validate, pick the best.
7. **Model tuning and ensembling** — hyperparameter search, combine models (Lines 13–15).
8. **Deployment** — package the pipeline, serve it behind an API or batch job.
9. **Testing** — A/B test against the current system; beta users.
10. **Monitoring & optimisation** — watch for data drift and performance decay, retrain, version models and data.

Each later stage can send you back to an earlier one: a poor metric in step 6 often means better features (step 5) or more data (step 2).

NEW: Practitioners call steps 8–10 **MLOps**. Common 2026 tooling: MLflow or Weights & Biases for experiment tracking, FastAPI or BentoML for serving, Docker for packaging, Evidently for drift monitoring.

KEY: ML is iterative — expect to loop back.
KEY: Preprocessing, EDA and features usually take more time than modelling.

@page v=10 viz=cycle title="Data engineer vs analyst vs scientist vs ML engineer" vp={"mode":"roles","center":"The data team"}
cap: Four roles that hand work to each other around the same data.
---
| Role | Main job | Key skills |
|---|---|---|
| **Data engineer** | Build pipelines that move and store data reliably (ETL/ELT, warehouses, lakes) | SQL, Python, Spark, Airflow, cloud, data modelling |
| **Data analyst** | Answer business questions from data; dashboards and reports | SQL, Excel, Power BI / Tableau, statistics, communication |
| **Data scientist** | Explore data, build and evaluate predictive models | Python, statistics, ML, EDA, experimentation, domain sense |
| **ML engineer** | Turn models into reliable production systems; scale and monitor them | Software engineering, MLOps, APIs, Docker, cloud |

In small companies one person may play all four parts; large companies separate them. A common path: start as an analyst, learn ML to become a data scientist, or add software engineering to become an ML engineer.

NEW: Many teams now also have **AI engineers**, who build products on top of pre-trained large language models (prompting, retrieval, evaluation). Classic ML skills from this course remain the foundation for evaluating any model.

KEY: Engineers build the plumbing, analysts explain the past, scientists predict, ML engineers ship.

@page v=11 viz=tensor title="What are tensors?"
cap: A tensor is a container of numbers with any number of axes: a scalar (0D), vector (1D), matrix (2D) and a cube of numbers (3D).
---
A **tensor** is the general name for an n-dimensional array of numbers. Machine-learning libraries store everything as tensors.

| Rank (ndim) | Name | Example | Shape |
|---|---|---|---|
| 0 | Scalar | a single CGPA, 8.1 | `()` |
| 1 | Vector | one student: [8.1, 120, 1] | `(3,)` |
| 2 | Matrix | 100 students × 3 features | `(100, 3)` |
| 3 | 3D tensor | a time series: samples × timesteps × features | `(32, 50, 4)` |
| 4 | 4D tensor | a batch of images: batch × height × width × channels | `(32, 224, 224, 3)` |
| 5 | 5D tensor | a batch of videos: batch × frames × h × w × c | `(8, 16, 224, 224, 3)` |

Three properties describe any tensor: **rank** (number of axes, `ndim`), **shape** (length along each axis) and **size** (total number of elements, the product of the shape).

```python
import numpy as np
x = np.array([[8.1, 120, 1], [7.4, 98, 0]])
x.ndim, x.shape, x.size        # (2, (2, 3), 6)
```

A careful note on language: a *3-dimensional vector* has 3 elements but rank 1. "Dimension" can mean the length of a vector or the number of axes — the context tells you which.

KEY: Tensors generalise scalars, vectors and matrices.
KEY: rank = number of axes; shape = size of each axis.
KEY: Tabular data = 2D, time series = 3D, images = 4D, video = 5D.

@page v=12 viz=cycle title="Setting up: Anaconda, Jupyter and Colab" vp={"mode":"tools","center":"Your toolkit"}
cap: A modern Python ML toolkit — an environment manager, a notebook, and the core libraries.
---
You need Python, a way to manage packages, and a notebook to experiment in.

## Option A — Anaconda / Miniconda

Anaconda bundles Python with hundreds of data-science packages and the `conda` package manager. Miniconda (or Miniforge) is the lightweight version: install it, then create a separate **environment** per project so library versions don't clash.

```bash
conda create -n ml python=3.12
conda activate ml
conda install -c conda-forge numpy pandas scikit-learn matplotlib seaborn jupyterlab
jupyter lab
```

## Option B — uv (fast, modern pip)

```bash
uv venv --python 3.12
source .venv/bin/activate          # Windows: .venv\Scripts\activate
uv pip install numpy pandas scikit-learn matplotlib seaborn jupyterlab xgboost optuna
```

## Option C — Google Colab

A free hosted Jupyter notebook in the browser with GPUs available. Nothing to install; files live in Google Drive. Ideal for following this course on any computer.

## Jupyter basics

Cells run code or render Markdown; `Shift+Enter` runs a cell; the kernel keeps variables in memory between cells. Restart and run all before trusting results — out-of-order execution causes subtle bugs.

NEW: Current versions as of late 2026: **scikit-learn 1.9** (June 2026, supports Python 3.11–3.14), **pandas 3.0** (January 2026), **XGBoost 3.4** and **Optuna 5.1**. All code in this guide targets these.

KEY: Use one environment per project (conda or uv).
KEY: Colab is the zero-setup option.
KEY: Restart & run all before you trust a notebook.

@page v=13 viz=sigmoid title="End-to-end toy project" vp={"mode":"toy"}
cap: The toy project's model: probability of placement rises smoothly across the CGPA–IQ plane.
---
Let's run the whole life cycle on a tiny dataset: **predict whether a student gets placed** from CGPA and IQ.

## Steps

1. **Load & preprocess** — read the CSV, drop the useless index column, check for missing values.
2. **EDA** — scatter plot CGPA vs IQ coloured by placement; the classes separate fairly well.
3. **Extract input and output** — `X = df[["cgpa", "iq"]]`, `y = df["placement"]`.
4. **Train-test split** — hold out data the model never sees during training.
5. **Scale** — put CGPA (≈5–9) and IQ (≈50–150) on the same scale.
6. **Train** — logistic regression.
7. **Evaluate** — accuracy on the test set; plot the decision boundary.
8. **Deploy** — save the pipeline to disk and load it inside a web app.

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import joblib

df = pd.read_csv("placement.csv")
X, y = df[["cgpa", "iq"]], df["placement"]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

model = make_pipeline(StandardScaler(), LogisticRegression())
model.fit(X_tr, y_tr)
print(accuracy_score(y_te, model.predict(X_te)))
joblib.dump(model, "placement_model.joblib")
```

Notice the scaler is inside the pipeline: it learns its mean and standard deviation from the training split only, which prevents **data leakage** from the test set.

KEY: Every project follows load → EDA → split → preprocess → train → evaluate → save.
KEY: Fit preprocessing on training data only; pipelines make this automatic.

@page v=14 viz=flow title="How to frame a machine learning problem" vp={"mode":"frame"}
cap: Framing flows from the business goal to a shippable model — each box is a question to answer before writing code.
---
The video's example: **Netflix wants to reduce churn** (customers cancelling). Before touching data, answer these questions.

1. **Business problem → ML problem.** "Reduce churn" becomes "predict which customers are likely to leave next month", so the business can act (discounts, better recommendations).
2. **Type of problem.** Supervised classification (churn yes/no) — or regression on a churn *probability* or score. Ask: what will be done with the output?
3. **Current solution.** Is there a rule-based system today? It is your baseline to beat.
4. **Data.** What do we have? Watch time, searches that found nothing, content completed vs abandoned, billing issues, device, plan. Which data can we actually get, legally and in time?
5. **Metrics.** Business metric (churn rate) and model metric (precision/recall, ROC-AUC). Missing a churner may cost more than a wasted discount — that decides which metric matters.
6. **Online or batch?** Daily batch scoring is probably enough for churn; fraud needs real-time.
7. **Check assumptions.** Will customer behaviour this year look like last year? Are features available at prediction time?

The output of framing is a one-page plan. Skipping it is the most common reason ML projects fail.

KEY: Translate the business goal into a precise prediction task first.
KEY: Know your baseline, your data, your metric and your serving mode before modelling.
