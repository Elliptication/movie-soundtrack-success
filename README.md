# Box Office × Soundtracks: What Drives a Film's Success?

An end-to-end data project that scrapes, joins, and models **313 English-language films (2021–2026) that grossed over $10M domestically**, to test which factors predict box office performance and whether a film's soundtrack popularity follows its commercial success.

**Team:** Aman Jha & Yining Deng · Final project for CS 2316 (Data Manipulation for Engineering Applications)
**Video walkthrough:** [youtu.be/xLIgGoB3oLc](https://youtu.be/xLIgGoB3oLc)

**Stack:** Python · pandas · NumPy · scikit-learn · BeautifulSoup · requests · Matplotlib · Seaborn · Google Colab

---

## Key findings

| Finding | Evidence |
|---|---|
| **Budget is the strongest single predictor of gross.** | In a standardized linear regression (R² ≈ 0.54 on a 20% held-out test set), budget had the largest coefficient: about **+$60M in domestic gross per standard deviation of budget**. |
| **Spending buys revenue, not good reviews.** | Spearman correlation of budget vs. gross = **0.58**; budget vs. rating = **0.10**; gross vs. rating = **0.18**. |
| **Popular soundtracks go with successful films.** | Soundtrack popularity correlates **0.53** with a composite success score built from gross, rating, and popularity percentiles. |
| **Films fall into two natural groups: blockbusters and everything else.** | K-means (k = 2, chosen by silhouette score) separated 48 "blockbusters" (avg. gross **$296M**, avg. budget $168M) from 266 standard releases (avg. gross **$54M**). |
| **Summer earns the most; December wins critics.** | July has the highest average gross per film (**$149M**), December is second (**$141M**) and has the highest share of critically successful films (**52%** rated above 7.0 on IMDb). |
| **Music films' soundtracks punch above their weight.** | In every Music-genre film, the soundtrack ranked higher among its peers than the film's gross did; Mystery (31%) and Horror (39%) had the lowest rates. |

---

## Data pipeline

Four sources, joined into one cleaned dataset:

```
Box Office Mojo (HTML scrape, 2021–2026)
        │  title, domestic gross, release date, distributor
        ▼
TMDB API ── search + detail endpoints
        │  budget, runtime, popularity, vote average, IMDb ID, language
        ▼
IMDb datasets (title.basics + title.ratings, millions of rows)
        │  joined on IMDb ID → genres, IMDb rating, original release year
        ▼
Deezer API ── album search + track endpoints
        │  soundtrack album, track count, mean track popularity
        ▼
phase2.csv  (313 films × 15 features)
```

| Source | Method | What it contributes |
|---|---|---|
| [Box Office Mojo](https://www.boxofficemojo.com/year/2026) | BeautifulSoup scrape of yearly charts | Domestic gross, release date, distributor |
| [TMDB API](https://developer.themoviedb.org/) | REST (search → detail) | Budget, popularity, runtime, vote average, IMDb ID |
| [IMDb Datasets](https://datasets.imdbws.com/) | Bulk TSV download | Genres, IMDb rating, original release year |
| [Deezer API](https://developers.deezer.com/api/) | REST (album search → tracks) | Soundtrack match and popularity ("Album Rank") |

### Data cleaning highlights

- **Duplicate titles across years.** Late-year hits (e.g. *Spider-Man: No Way Home*) appear on two yearly charts. Deduplicated on title + gross, keeping the earliest chart so the true release date survives.
- **Re-releases.** Filtered by keywords ("re-release", "anniversary"), then caught unlabeled re-releases by joining on IMDb ID and dropping anything whose original release year was before 2021.
- **Missing budgets.** TMDB stores unknown budgets as `0`; these were converted to NaN and filled with the median budget.
- **Entity matching.** TMDB search results were matched back to Box Office Mojo titles. Soundtracks were kept only if the album title contained "soundtrack" and the film's title, preferring "Original Motion Picture Soundtrack" among the top results. Non-English films, entries under 30 minutes, and single-track albums were removed.
- **Rate limiting.** Requests were throttled (`time.sleep`) and reused a shared `requests.Session`, with timeouts on every call.

---

## Analysis

| # | Method | Question |
|---|---|---|
| 1 | Multiple linear regression (scikit-learn, standardized features, train/test split) | How well do budget, rating, popularity, and soundtrack popularity predict gross? |
| 2 | K-means clustering with silhouette-score model selection, with and without the soundtrack feature | Do films form natural groups, and does soundtrack popularity change them? |
| 3 | Grouped aggregation by release month | How do volume, revenue, and critical success vary through the year? |
| 4 | Percentile-rank comparison by genre | In which genres does the soundtrack outperform the film? |
| 5 | Spearman correlation matrix with a composite success score | How are the success metrics related to each other? |

Spearman correlation was chosen over Pearson because box office gross is heavily right-skewed by a few blockbusters.

---

## Visualizations

**Regression: predicted (red) vs. actual (blue) gross on the test set**

<p>
  <img src="images/regression_rating_album.png" width="100%">
  <img src="images/regression_budget_popularity.png" width="100%">
</p>

**Correlation matrix (Spearman)**

<img src="images/correlation_heatmap.png" width="600">

**Seasonality**

<p>
  <img src="images/avg_gross_by_month.png" width="49%">
  <img src="images/critic_success_by_month.png" width="49%">
</p>
<p>
  <img src="images/total_gross_by_month.png" width="49%">
  <img src="images/releases_by_month.png" width="49%">
</p>

---

## Limitations

- **Correlation, not causation.** Bigger films get bigger marketing pushes for both the film and the soundtrack, so the soundtrack link may reflect overall exposure rather than any direct effect.
- **Soundtrack popularity is measured now, gross is measured at release.** Deezer popularity is a current snapshot, so older films have had more time to build streams.
- **Small groups.** Some genre results rest on very few films (e.g. 5 Music films), and 2026 is a partial year.
- **Median-filled budgets** shrink the variance of the budget feature for films whose budgets TMDB doesn't list.
- **Linear regression on raw gross** can predict negative values for small films; a log-scale model would likely fit better.

---

## Repository structure

```
├── CS2316final.ipynb   # full pipeline: collection, cleaning, analysis, visualizations
├── phase2.csv          # final cleaned dataset (313 films × 15 columns)
├── images/             # exported charts used in this README
└── README.md
```

### Dataset columns

`TMDB ID`, `Movie Title`, `Release Date`, `Total Gross`, `Budget`, `Runtime`, `Genres`, `Distributor`, `IMDB Rating`, `TMDB Popularity`, `TMDB Vote Average`, `Album ID`, `Album Title`, `Num Tracks`, `Album Rank` (mean Deezer track popularity; higher = more popular)

---

## Running it

The analysis section runs directly on `phase2.csv`:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn
```

Open `CS2316final.ipynb` and point the analysis functions at `phase2.csv` (the notebook was written for Google Colab, so paths reference a mounted Google Drive).

Re-running data collection from scratch requires:
- a TMDB API token (replace `<API KEY>` in the notebook),
- `title.basics.tsv.gz` and `title.ratings.tsv.gz` from [datasets.imdbws.com](https://datasets.imdbws.com/).

> **Note:** Deezer began blocking our API requests after data collection finished, so the soundtrack step may not be reproducible. `phase2.csv` is the snapshot all results are based on.
