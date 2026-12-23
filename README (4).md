# Real Estate Valuation with Machine Learning

Data science portfolio project · Regression, API and dashboard

An end-to-end project that predicts **property price per unit area** from age, transit access, nearby stores, location and transaction date, converts it to **million Naira**, and serves it through a **FastAPI** service and a **Streamlit** dashboard.

> **Headline finding.** A tuned Random Forest cuts error well below a predict-the-average baseline, with distance to the metro as the strongest predictor. The data is from **New Taipei, Taiwan (2012–2013)**, so the Naira figures are currency conversions, not Nigerian market valuations. This is a demonstration, not valuation advice.

---

## Table of contents
1. [Project overview](#1-project-overview)
2. [Repository structure](#2-repository-structure)
3. [Data](#3-data)
4. [Methodology](#4-methodology)
5. [Results](#5-results)
6. [Gaps between the brief and the data](#6-gaps-between-the-brief-and-the-data)
7. [Installation and running](#7-installation-and-running)
8. [FastAPI reference](#8-fastapi-reference)
9. [Streamlit dashboard](#9-streamlit-dashboard)
10. [Automating the data flow](#10-automating-the-data-flow)
11. [Deployment options](#11-deployment-options)
12. [Limitations and next steps](#12-limitations-and-next-steps)
13. [Troubleshooting](#13-troubleshooting)

---

## 1. Project overview

**Question.** Can a property's value be estimated reliably from a few measurable attributes?

**Pipeline.**

```
Excel data ──> feature engineering ──> impute / scale / encode / VIF ──> regressor
                                                                            │
                                                          models/model.joblib
                                                                            │
                                                  predict.py ──┬──> FastAPI
                                                               └──> Streamlit
```

The same pipeline code is used in training and serving, so inputs are transformed identically.

## 2. Repository structure

```
.
├── features.py          # loading, constants, feature engineering, VIF selector, pipeline
├── train.py             # EDA, model comparison, tuning, evaluation, interpretation
├── predict.py           # input checks, clipping, Naira conversion, price range
├── api.py               # FastAPI service
├── app.py               # Streamlit dashboard
├── data/                # Real_estate_valuation_data_set.xlsx
├── models/model.joblib  # fitted pipeline and metadata
├── reports/             # plots, vif.csv, cv_comparison.csv, metrics.json
└── requirements.txt
```

## 3. Data

414 sales, no missing values.

| Column | Meaning | Range |
|---|---|---|
| `transaction_date` | Decimal year | 2012.67 to 2013.58 |
| `house_age` | Years | 0 to 43.8 |
| `market_distance_m` | Distance to nearest MRT (metro) station, metres | 23 to 6,488 |
| `stores` | Convenience stores nearby | 0 to 10 |
| `latitude`, `longitude` | Location | 24.93–25.01, 121.47–121.57 |
| `price_unit` (target) | 10,000 TWD per ping (1 ping = 35.58 sq ft) | 7.6 to 117.5 |

**Naira conversion**

```
NGN per sq ft = price_unit × 10,000 / 35.5833 × exchange rate
price (₦ million) = NGN per sq ft × floor area / 1,000,000
```

The default rate is an approximate ₦43 per Taiwan dollar (December 2026); update it before use. Floor area is supplied by the user and is not a model input.

## 4. Methodology

### 4.1 Exploratory analysis
Correlation heatmap, histograms and boxplots are saved to `reports/`. Points beyond 1.5 × IQR: metro distance 37, longitude 35, latitude 8, price 3. They were kept, as there is no evidence that they are errors.

### 4.2 Feature engineering

| Feature | Definition |
|---|---|
| `log_market_distance` | `log(1 + distance)`; replaces raw distance |
| `stores_per_km` | `stores / (1 + distance / 1000)` |
| `km_from_centre` | Approximate distance from the median coordinates |
| `age_band` | new (≤5 years), mid (≤20), old |

Property age is already supplied as `house_age`. Price per sq ft comes from the target, so using it as a feature would leak the answer.

### 4.3 Preprocessing
- Median imputation for numbers and most-frequent for categories (safeguards only).
- Standard scaling, and one-hot encoding of `age_band`.
- **Multicollinearity:** the feature with the highest variance inflation factor is dropped until all are ≤ 10. In the final model this removes `stores_per_km` (initial VIF 60.7).

### 4.4 Model selection and tuning
- 80/20 train/test split (seed 42).
- Nine algorithms compared by 10-fold cross-validation on the training set: Linear, Ridge, Lasso, ElasticNet, KNN, SVR, Random Forest, Extra Trees, Gradient Boosting.
- The best three were tuned with randomised search (up to 25 combinations each).
- **Selected:** Random Forest (400 trees, `max_features=0.5`, `min_samples_leaf=2`).

### 4.5 Metrics
RMSE (penalises large errors), MAE (typical error) and R² (share of variance explained).

### 4.6 Price range and deployment model
The "likely range" adds the 10th and 90th percentiles of out-of-fold errors to the estimate (about 80% coverage expected; not checked on the test set). After evaluation the model is refitted on all 414 rows.

## 5. Results

Errors are in target units (10,000 TWD per ping).

### 5.1 Cross-validation, before tuning

| Model | RMSE | MAE | R² |
|---|---|---|---|
| Random Forest | 7.70 | 5.06 | 0.66 |
| Extra Trees | 7.82 | 5.12 | 0.65 |
| SVR | 7.82 | 5.25 | 0.65 |
| Lasso | 8.06 | 5.47 | 0.63 |
| ElasticNet | 8.08 | 5.51 | 0.63 |
| Ridge | 8.09 | 5.51 | 0.62 |
| Linear | 8.10 | 5.51 | 0.62 |
| Gradient Boosting | 8.25 | 5.37 | 0.59 |
| KNN | 8.70 | 6.10 | 0.57 |

### 5.2 After tuning

| Cross-validation RMSE | Value |
|---|---|
| Random Forest | 7.28 |
| Extra Trees | 7.44 |
| SVR | 7.66 |

| Hold-out test | RMSE | MAE | R² |
|---|---|---|---|
| Random Forest | 5.28 | 3.59 | 0.83 |
| Predict the training mean | 13.11 | n/a | n/a |

**Read with care.** The hold-out score is much better than cross-validation, which suggests a favourable split. Cross-validation is the safer guide, and even it is slightly optimistic because the same folds were used to tune.

### 5.3 What drives predictions

Permutation importance (rise in test RMSE when a column is shuffled):

| Input | Rise in RMSE |
|---|---|
| Distance to metro | 4.34 |
| Latitude | 2.35 |
| Longitude | 1.78 |
| House age | 1.72 |
| Transaction date | 0.28 |
| Convenience stores | 0.13 |

Related inputs share information, so a low score does not prove a factor is irrelevant. See `reports/partial_dependence.png` for the shape of each effect.

## 6. Gaps between the brief and the data

1. Prices are Taiwanese unit prices, not Nigerian total prices.
2. There is no "busy market" field; metro distance is a proxy.
3. There are no missing values or categorical columns.
4. There is no floor area, property type, bedroom count or title information.
5. Current valuation dates fall outside the data and are clipped.

## 7. Installation and running

Requirements: **Python 3.12 or newer** (the pinned versions were built on 3.12).

```bash
python -m venv venv
# macOS/Linux:   source venv/bin/activate
# Windows (PS):  venv\Scripts\Activate.ps1

pip install --upgrade pip
pip install -r requirements.txt

python train.py                    # regenerates reports/ and models/
uvicorn api:app --port 8000        # docs: http://localhost:8000/docs
streamlit run app.py               # second terminal, http://localhost:8501
```

## 8. FastAPI reference

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Status and model name |
| POST | `/predict` | Price estimate from a JSON body |

| Field | Required | Notes |
|---|---|---|
| `transaction_date` | Yes | Decimal year, 1900–2100 |
| `house_age` | Yes | 0–200 |
| `market_distance_m` | Yes | 0 or more |
| `stores` | Yes | Whole number, 0–100 |
| `latitude`, `longitude` | No | Training median if omitted |
| `area_sqft` | No | Default 1000 |
| `twd_to_ngn` | No | Default 43 |

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"transaction_date":2013.25,"house_age":10,"market_distance_m":300,"stores":6}'
```

```json
{
  "price_million_ngn": 567.35,
  "likely_range_million_ngn": [472.58, 642.43],
  "price_ngn_per_sqft": 567350,
  "price_unit_10k_twd_per_ping": 46.95,
  "warnings": ["latitude not given; used the median", "longitude not given; used the median"]
}
```

Invalid inputs return `422`. Valid inputs outside the training range are clipped and listed in `warnings`.

## 9. Streamlit dashboard

- **Sidebar:** valuation date, sliders for age, distance, stores and location, floor area, exchange rate.
- **Estimate:** price, likely range and price per sq ft, with warnings.
- **Charts:** Plotly scatter of price against distance with your property marked, and a feature importance bar chart.

The dashboard calls `predict.py` directly, so the API does not need to be running. The default date is today, so expect a clipping warning.

## 10. Automating the data flow

**Implemented:** rerunning `python train.py` rebuilds reports and the model from the Excel file.

**Recommended, not yet built**
- Validate new sales (positive prices, plausible coordinates, no duplicates) before adding them.
- Retrain on a schedule and keep the new model only if it beats the current one.
- Log predictions against actual sale prices to detect drift.

## 11. Deployment options

- **Streamlit Community Cloud:** connect a GitHub repo and set the main file to `app.py`. Commit `data/` and `models/`.
- **Render, Railway or a VPS:** start the API with `uvicorn api:app --host 0.0.0.0 --port $PORT`.
- The API has no authentication or rate limiting; add both before public use.

## 12. Limitations and next steps

- Small, old, single-area dataset; do not apply it elsewhere.
- Random splits do not test forecasting into later periods.
- **Next:** collect local sales with price, date, location, floor area, property type, bedrooms and title; retrain; test on the most recent sales; try XGBoost or LightGBM.

## 13. Troubleshooting

| Problem | Fix |
|---|---|
| `pip` cannot find a pinned version | Check `python --version` is 3.12 or newer |
| Errors loading `model.joblib` | Rerun `python train.py` with your installed versions |
| `FileNotFoundError` | Run commands from the project folder |
| `ERR_ADDRESS_INVALID` | Browse to `localhost`, not `0.0.0.0` |
| Port already in use | Add `--port 8001` (API) or `--server.port 8502` (Streamlit) |

## Disclaimer
Educational project. Estimates are not a professional property valuation and should not be used for buying, selling or lending decisions.
