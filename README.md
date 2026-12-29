# GROUP53_CENG313 README

Kaggle Playground Series S5E1: Forecasting Sticker Sales
https://www.kaggle.com/competitions/playground-series-s5e1
 
## Team Members 
| Name | Student ID | GitHub Username |
|------|------------|-----------------| 
| Simge Altın | 23118080076 | simgealtin |

## Dataset
Kaggle Playground Series S5E1: Forecasting Sticker Sales. The task is to predict daily sticker sales (`num_sold`) for different countries, stores and products. The evaluation metric is MAPE.

- `train.csv`: 230,130 rows, 2010-01-01 to 2016-12-31
- `test.csv`: 98,550 rows, 2017-01-01 to 2019-12-31 (no `num_sold`)
- Columns: `id`, `date`, `country`, `store`, `product`, `num_sold`
- 6 countries x 3 stores x 5 products = 90 series
- `num_sold` has 8,871 missing values (3.9%), 99% of them in the Holographic Goose series of Canada and Kenya

## Approach (Assignment 1)
**EDA:** missing value analysis, yearly/monthly/weekday patterns, breakdown by country, store and product.

Key findings:
- `num_sold` is right-skewed, so a `log1p` transform is used for the target.
- Kenya sells far less (mean ~20) than other countries (mean 540-1420); this causes the second peak in the log distribution.
- Weekday effect is strong (Sunday ~22% higher than Monday); monthly seasonality is weaker (~6%).
- There is no clear overall yearly trend.

**Validation:** time-based split (train on 2010-2015, validate on 2016), since the test set is in the future.

**Missing values:** rows with missing `num_sold` are dropped for the baselines.

**Features:** month, day of week, day of year, weekend flag, country, store, product.

**Baselines:** Naive (series mean), Ridge (one-hot features), LightGBM (categorical features). Ridge and LightGBM are trained on `log1p(num_sold)`.

Reusable code is in `src/` (`data.py`, `models.py`, `utils.py`) and used by the notebooks.

## Results (Assignment 1)
| Model | Validation MAPE (%) |
|-------|---------------------|
| Naive (series mean) | 18.78 |
| Ridge (log1p target) | 17.47 |
| LightGBM (log1p target) | 14.91 |

**Error analysis (LightGBM, validation):**

| Country | MAPE (%) |
|---------|----------|
| Norway | 28.45 |
| Kenya | 20.86 |
| Canada | 14.32 |
| Italy | 10.48 |
| Singapore | 8.07 |
| Finland | 7.62 |

The errors are concentrated in Norway and Kenya. Norway's yearly mean sales decrease after 2011 (1622 in 2011, 1131 in 2016). Since the baseline models do not use the year, they learn the average level of the training years and over-predict in 2016. This will be addressed in Assignment 2.

## Approach (Assignment 2)
**Goal:** implement our own solution and compare it against the Assignment 1 baselines, using the same time-based validation (train 2010-2015, validate 2016).

**Final model:** LightGBM trained on `log1p(num_sold)` with the following features:
- `country`, `store`, `product` (native categorical features)
- month, day of week, day of year, weekend flag
- sin/cos cyclic encoding of month, day of week and day of year
- the year as a numeric feature

**Experiments (each change was added to the baseline and measured separately):**
- **Cyclic date features:** small gain (14.91 -> 14.78).
- **Holiday flag** (country-specific, `holidays` library): no gain (14.97 alone, 14.84 combined with cyclic features), so it is not used.
- **Recency weights:** helped without the year feature (12.14) but added nothing with it (6.82), so they are not used.
- **Year feature:** the largest gain (14.78 -> 6.79). Country sales levels shift from year to year (e.g. Norway: 1622 in 2011, 1205 in 2015), and a tree model treats unseen years like the latest training year, so the most recent level is assumed to continue.

**Final training:** the model is retrained on all training data (2010-2016, rows with missing `num_sold` dropped) and predicts the test set (2017-2019).

**Limitation:** validation covers only one year ahead, while the test set covers three years. Validation was therefore optimistic, and the year feature assumes the 2016 level continues until 2019.

Reusable code is in `src/` (`data.py`: feature functions, `models.py`: training functions, `utils.py`: metric and split) and is imported by both notebooks.

## Results (Assignment 2)
**Validation (train 2010-2015, validate 2016):**

| Model | Validation MAPE (%) |
|-------|---------------------|
| Naive (series mean) | 18.78 |
| Ridge (log1p target) | 17.47 |
| A1 LightGBM baseline | 14.91 |
| + cyclic date features | 14.78 |
| + holiday feature | 14.97 |
| + cyclic + holiday | 14.84 |
| + recency weights (decay 0.7) | 12.14 |
| + year feature (final) | 6.79 |
| + year + recency weights | 6.82 |

**Error analysis by country (validation MAPE %):**

| Country | A1 baseline | A2 final |
|---------|-------------|----------|
| Norway | 28.45 | 8.42 |
| Kenya | 20.86 | 7.76 |
| Canada | 14.32 | 6.69 |
| Italy | 10.48 | 5.67 |
| Singapore | 8.07 | 6.02 |
| Finland | 7.62 | 6.24 |

**Kaggle (late submission):**

| Model | Public score | Private score |
|-------|--------------|---------------|
| A1 LightGBM baseline | 0.13275 | 0.15166 |
| A2 final (LightGBM + cyclic + year) | 0.12535 | 0.16390 |

The public score improved slightly, but the private score got worse. The large validation gain did not carry over to the leaderboard because validation covered only one year ahead. Screenshots are in `submissions/`.

**Next steps:** use a multi-year validation split (e.g. train 2010-2013, validate 2014-2016), model the yearly level trend explicitly or use external data such as GDP, and try ensembles.

## How to Run
1. Download `train.csv`, `test.csv` and `sample_submission.csv` from the Kaggle competition's Data tab.
2. Place them in a folder (the `data/` folder in the repository root is git-ignored, or a Google Drive folder such as `CENG313_data/`).
3. Open the notebook you want to run in Google Colab:
   - `assignment1_eda_baseline.ipynb`: EDA and baseline models
   - `assignment2_solution.ipynb`: improved solution (it reuses the same `src/` functions and reproduces the Assignment 1 baseline first)
4. Run the first cell (clones this repository, or pulls it if it already exists, and adds `src/` to the path), then mount Google Drive.
5. Set `DATA_DIR` in the notebook to the folder that contains the CSV files (e.g. `/content/drive/MyDrive/CENG313_data/`). The path must end with `/`.
6. Run all cells in order (Runtime -> Restart session and run all). Each notebook is committed with its outputs saved, so it can also be read on GitHub without running it.
7. Install the required libraries with `pip install -r requirements.txt` (Colab already has most of them). `assignment2_solution.ipynb` also needs the `holidays` package, which is installed by a `!pip install holidays` cell near the top of the notebook.
8. The notebooks write a submission CSV (`submission_lgbm_baseline.csv` for Assignment 1, `submission_a2_year.csv` for Assignment 2) to the Colab working directory. Upload it manually to Kaggle as a late submission, since the competition is closed.

## Progress Log
| Date | What |
|------|------|
| 2026-11-07 | Repo created, basic EDA (missing values, date ranges, country distribution) |
| 2026-11-08 | Time series EDA, product and store breakdown |
| 2026-11-10 | MAPE and time split, Naive/Ridge/LightGBM baselines, error analysis, first Kaggle submission |
| 2026-12-20 | Assignment 2 notebook created, baseline reproduced |
| 2026-12-23 | Cyclic and holiday features tested |
| 2026-12-26 | Year feature and recency weights tested, country-level error analysis, final model, Kaggle late submission |
| 2026-12-29 | Comparison table, conclusion, README update, tagged assignment2 |

## Kaggle Submission History
| Date | Method | Public Score | Private Score |
|------|--------|--------------|---------------|
| 2026-11-10 | LightGBM baseline (log1p target, trained on all of train) | 0.13275 | 0.15166 |
| 2026-12-26 | A2: LightGBM + cyclic + year feature | 0.12535 | 0.16390 |
