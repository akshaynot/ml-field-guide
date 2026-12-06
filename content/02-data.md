@chapter id=data n=2 color=#0a5cff title="Gathering Data & Exploratory Analysis" short="Data & EDA" viz=table vp={"mode":"csv"}
cap: Data arrives from a source and lands in a pandas DataFrame — rows are observations, columns are features.
---
Models are only as good as their data. This line covers the five ways you'll usually get data into Python — CSV, JSON, SQL, APIs and web scraping — and then the first thing you do with it: **exploratory data analysis (EDA)**. EDA means asking the data questions, one column at a time (univariate), in pairs (bivariate) and all together (multivariate), until you understand it well enough to clean it and engineer features.

All code uses **pandas 3**, where text columns get a dedicated `str` dtype and copy-on-write is always on.

@page v=15 viz=table title="Working with CSV files" vp={"mode":"csv"}
cap: A CSV file streams into a DataFrame, cell by cell.
---
CSV (comma-separated values) is the most common data format: plain text, one row per line, values separated by a delimiter. `pd.read_csv` has a parameter for nearly every messy situation.

```python
import pandas as pd
df = pd.read_csv("aug_train.csv")                       # local file or URL
df = pd.read_csv("movies.tsv", sep="\t")                # tab-separated
df = pd.read_csv("data.csv", index_col="enrollee_id")   # use a column as index
df = pd.read_csv("data.csv", header=1)                  # header is on row 2
df = pd.read_csv("data.csv", usecols=["city", "gender", "target"])
df = pd.read_csv("data.csv", skiprows=[0, 2], nrows=1000)
df = pd.read_csv("data.csv", encoding="latin-1")        # non-UTF-8 files
df = pd.read_csv("data.csv", on_bad_lines="skip")       # skip malformed rows
df = pd.read_csv("data.csv", dtype={"target": "int8"})  # save memory
df = pd.read_csv("ipl.csv", parse_dates=["date"])       # real datetime column
df = pd.read_csv("data.csv", converters={"team": lambda s: s.replace("Royal Challengers Bangalore", "RCB")})
df = pd.read_csv("data.csv", na_values=["-", "?", "Male "])  # treat as missing
```

## Large files: read in chunks

```python
for chunk in pd.read_csv("huge.csv", chunksize=100_000):
    process(chunk)
```

## Tips

- Always check `df.shape`, `df.head()` and `df.dtypes` right after loading.
- Use the right `dtype` early: categories and small ints cut memory dramatically.
- For very large data, `engine="pyarrow"` reads faster, and Parquet files beat CSV for speed and types.

NEW: In pandas 3.0, string columns load as the new `str` dtype instead of `object`. Code that checks `df[col].dtype == object` needs updating — use `pd.api.types.is_string_dtype(df[col])`.

KEY: `read_csv` handles separators, headers, encodings, dates, missing-value markers and chunking.
KEY: Inspect shape, head and dtypes immediately after loading.

@page v=16 viz=table title="Working with JSON and SQL" vp={"mode":"json"}
cap: JSON records or SQL query results become the same tabular DataFrame.
---
## JSON

JSON (JavaScript Object Notation) is how most web services exchange data: nested key–value objects and lists.

```python
df = pd.read_json("recipes.json")                  # list of records
df = pd.read_json("https://api.example.com/data")  # straight from a URL
# nested JSON → flat table
import json
from pandas import json_normalize
data = json.load(open("orders.json"))
flat = json_normalize(data, record_path="items", meta=["order_id", "customer"])
```

## SQL

Business data usually lives in relational databases (MySQL, PostgreSQL, SQLite). Connect with SQLAlchemy and let the database do filtering before pandas sees the rows.

```python
from sqlalchemy import create_engine
engine = create_engine("mysql+pymysql://user:password@localhost/world")
df = pd.read_sql_query("SELECT * FROM city WHERE countrycode = 'IND'", engine)
df = pd.read_sql_table("country", engine)
```

Keep credentials out of notebooks — read them from environment variables.

KEY: `read_json` + `json_normalize` flatten nested web data.
KEY: `read_sql_query` pulls only the rows you need via SQLAlchemy.

@page v=17 viz=table title="Fetching data from an API" vp={"mode":"api"}
cap: A REST API returns JSON page by page; each page becomes rows in the table.
---
An **API** (Application Programming Interface) lets your code request data from a service — movies from TMDB, prices from an exchange, weather, tweets. Most return JSON over HTTP.

```python
import requests, pandas as pd, os
key = os.environ["TMDB_API_KEY"]
frames = []
for page in range(1, 51):
    r = requests.get("https://api.themoviedb.org/3/movie/top_rated",
                     params={"api_key": key, "language": "en-US", "page": page}, timeout=10)
    r.raise_for_status()
    frames.append(pd.DataFrame(r.json()["results"])[["id", "title", "overview", "release_date", "popularity", "vote_average", "vote_count"]])
movies = pd.concat(frames, ignore_index=True)
movies.to_csv("tmdb_top_rated.csv", index=False)
```

## Good habits

- **Pagination**: loop until there are no more pages.
- **Rate limits**: sleep between calls or respect `Retry-After` headers.
- **Errors**: check status codes; retry with back-off.
- **Secrets**: never hard-code API keys.
- **Cache** raw responses to disk so you don't refetch while experimenting.

KEY: APIs return JSON; loop over pages and concatenate into one DataFrame.
KEY: Respect rate limits and keep keys in environment variables.

@page v=18 viz=table title="Fetching data with web scraping" vp={"mode":"scrape"}
cap: Scraping turns an HTML page into rows by locating repeating elements.
---
When there is no API, you can **scrape** a web page: download its HTML and extract the parts you need. The video scrapes company names, ratings and reviews from a listings site.

```python
import requests, pandas as pd
from bs4 import BeautifulSoup

headers = {"User-Agent": "Mozilla/5.0 (learning project)"}
rows = []
for page in range(1, 11):
    html = requests.get(f"https://example.com/companies?page={page}", headers=headers, timeout=10).text
    soup = BeautifulSoup(html, "lxml")
    for card in soup.find_all("div", class_="company-card"):
        rows.append({
            "name": card.find("h2").get_text(strip=True),
            "rating": float(card.find("span", class_="rating").text),
            "reviews": card.find("a", class_="reviews").text.split()[0],
        })
df = pd.DataFrame(rows)
```

For simple HTML tables, `pd.read_html(url)` returns a list of DataFrames in one line.

## Be a good citizen

Check the site's terms of service and `robots.txt`, scrape slowly, and prefer an official API or dataset when one exists. Pages that build their content with JavaScript need a browser automation tool such as Playwright or Selenium.

KEY: requests downloads HTML; BeautifulSoup finds elements by tag and class.
KEY: `pd.read_html` grabs tables directly.
KEY: Respect terms of service and rate-limit your requests.

@page v=19 viz=table title="Understanding your data" vp={"mode":"understand"}
cap: Before analysis, ask the basic questions — shape, types, missing values, duplicates, summary statistics.
---
Before any plotting, ask the dataset seven basic questions (the video uses the Titanic data).

| Question | Code |
|---|---|
| How big is it? | `df.shape` |
| What does it look like? | `df.head()`, `df.sample(5)` |
| What are the column types? | `df.info()` |
| Are there missing values? | `df.isna().sum()` |
| What do the numbers look like? | `df.describe()` |
| Are there duplicate rows? | `df.duplicated().sum()` |
| How do columns relate? | `df.corr(numeric_only=True)["Survived"]` |

`df.sample` is better than `head` because the first rows are often sorted or special. `describe()` shows count, mean, standard deviation, min, quartiles and max: look for impossible values (negative ages), suspicious maxima (outliers), and columns whose count is lower than the row count (missing data).

```python
df = pd.read_csv("titanic.csv")
print(df.shape)
df.info()
print(df.isna().mean().sort_values(ascending=False))   # share missing per column
print(df.describe(include="all").T)
print(df.duplicated().sum())
```

KEY: shape, sample, info, isna, describe, duplicated, corr — run them on every new dataset.
KEY: Look for impossible values, low counts and odd maxima.

@page v=20 viz=hist title="EDA: univariate analysis" vp={"mode":"skew"}
cap: A histogram reveals a column's shape — here a right-skewed distribution with a long tail.
---
**Univariate analysis** studies one column at a time. The tools depend on the type.

## Categorical columns

- **Count plot** — `sns.countplot(x="Survived", data=df)` or `df["Pclass"].value_counts().plot(kind="bar")`: how often each category appears, and whether classes are imbalanced.
- **Pie chart** — `value_counts().plot(kind="pie", autopct="%.1f%%")`: shares of a whole (use sparingly).

## Numerical columns

- **Histogram** — `sns.histplot(df["Age"], bins=30)`: the shape of the distribution.
- **KDE / distplot** — a smoothed density curve: `sns.kdeplot(df["Age"])`.
- **Box plot** — `sns.boxplot(x=df["Fare"])`: median, quartiles and outliers at a glance.

## What to look for

- **Skewness**: `df["Fare"].skew()` — positive means a long right tail (prices, incomes). Highly skewed features may need a log or power transform (Line 3).
- **Modality**: two humps suggest two hidden groups.
- **Outliers**: points beyond the box plot whiskers.
- **Range and units**: do values make sense?

$$\text{skew} = \frac{1}{n}\sum_{i}\left(\frac{x_i-\bar{x}}{s}\right)^3$$

KEY: Count plots and pies for categories; histograms, KDEs and box plots for numbers.
KEY: Check skew, modality, outliers and range for every numeric column.

@page v=21 viz=scatter3 title="EDA: bivariate and multivariate analysis"
cap: Three features plotted together in 3D, coloured by species — clusters that are invisible in single columns appear.
---
**Bivariate analysis** looks at two columns together; **multivariate** at three or more. Pick the plot by the types involved.

| Pair | Plot | Seaborn |
|---|---|---|
| numeric – numeric | Scatter plot | `sns.scatterplot(x="total_bill", y="tip", hue="sex", data=tips)` |
| numeric – categorical | Bar (mean) or box plot | `sns.barplot(x="Pclass", y="Age", hue="Sex", data=titanic)` / `sns.boxplot(...)` |
| numeric – categorical | Overlaid distributions | `sns.kdeplot(data=titanic, x="Age", hue="Survived")` |
| categorical – categorical | Heatmap of a crosstab | `sns.heatmap(pd.crosstab(titanic.Pclass, titanic.Survived))` |
| many numeric | Pair plot | `sns.pairplot(iris, hue="species")` |
| correlations | Correlation heatmap | `sns.heatmap(df.corr(numeric_only=True), annot=True)` |
| over time | Line plot | `sns.lineplot(x="year", y="passengers", data=flights)` |
| hierarchical | Cluster map | `sns.clustermap(pd.crosstab(...))` |

Adding `hue`, `style` and `size` turns a 2D scatter into a multivariate plot.

## Correlation, carefully

Pearson correlation $r$ measures **linear** association between −1 and +1:

$$r = \frac{\sum (x_i-\bar x)(y_i-\bar y)}{\sqrt{\sum (x_i-\bar x)^2}\sqrt{\sum (y_i-\bar y)^2}}$$

A near-zero $r$ does not mean "no relationship" — a U-shape has $r \approx 0$. And correlation is not causation.

KEY: Choose plots by type pair: scatter, box/bar, crosstab heatmap, pair plot.
KEY: Use hue to add a third variable.
KEY: Pearson r only measures linear relationships.

@page v=22 viz=hist title="Automated EDA with profiling reports" vp={"mode":"grid"}
cap: A profiling report computes distributions for every column at once — four of them shown here as small multiples.
---
Writing EDA code for every column is repetitive. **Profiling tools** generate a full HTML report in one line: overview, per-variable statistics and histograms, interactions, correlations, missing-value patterns, duplicates, and *alerts* (high correlation, skew, constant columns, high cardinality).

```python
# pip install ydata-profiling
import pandas as pd
from ydata_profiling import ProfileReport

df = pd.read_csv("titanic.csv")
profile = ProfileReport(df, title="Titanic report", explorative=True)
profile.to_file("titanic_report.html")
```

For big data, use `minimal=True` or profile a sample. To compare train and test sets, use `profile.compare(other_profile)`.

## What it saves you

- A first look at every column in seconds.
- Alerts that point to cleaning work: missing values, zeros, duplicates, skewed or constant columns.
- Correlation matrices (Pearson, Spearman, Cramér's V for categories).

It's a starting point, not a replacement for thinking: always follow up alerts with your own targeted analysis.

NEW: The library formerly called **pandas-profiling** was renamed **ydata-profiling**; import from `ydata_profiling`. Alternatives include Sweetviz and D-Tale.

KEY: One line generates a full EDA report with alerts.
KEY: Use reports to find issues fast, then investigate by hand.
