# NYC Taxi Fare Prediction

End-to-end machine learning pipeline that predicts the fare of a New York yellow-cab ride from a 100,000-trip sample of the BigQuery public dataset (`tlc_yellow_trips_2022`). Seven regressors and a voting ensemble are trained, compared and tracked in MLflow.

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)
![BigQuery](https://img.shields.io/badge/BigQuery-669DF6?style=flat-square&logo=googlebigquery&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-1B6AC6?style=flat-square)
![MLflow](https://img.shields.io/badge/MLflow-0194E2?style=flat-square&logo=mlflow&logoColor=white)

**Authors:** Gabriele Cola, Swann Etro

---

## Results

Test set, 20% hold-out. Lower RMSE and MAE are better; fares are in US dollars.

| Model | RMSE | MAE | R² |
|---|---:|---:|---:|
| **XGBoost** | **2.90** | 0.70 | **0.953** |
| Random Forest | 3.10 | **0.61** | 0.946 |
| Gradient Boosting | 3.39 | 0.88 | 0.936 |
| VotingRegressor (ensemble) | 3.64 | 1.41 | 0.925 |
| MLP | 4.00 | 1.66 | 0.910 |
| Linear Regression | 5.38 | 2.52 | 0.837 |
| Ridge | 5.38 | 2.52 | 0.837 |
| Lasso | 5.42 | 2.53 | 0.835 |

Tree ensembles clearly beat the linear baselines: XGBoost has the lowest RMSE, Random Forest the lowest MAE. A `RandomizedSearchCV` on Ridge does not move it past the linear ceiling (test RMSE 5.38). True-vs-predicted plots for every model are in `plots_*/`.

---

## Pipeline

| Step | What happens | Module |
|---|---|---|
| 1. Import | Pulls 100k random trips from BigQuery | `data_loader.py` |
| 2. Pre-processing | Type conversion, NA imputation, outlier removal on trip distance (1st–99th percentile) | `pre_processing.py` |
| 3. EDA | Distributions, peak hours, seasonality, anomalies, correlation heatmap | notebook |
| 4. Feature engineering | Temporal features, label encoding, 80/20 split, `StandardScaler` | `feature_engineering.py` |
| 5. Modelling | Trains 7 models and a `VotingRegressor`, reports RMSE, MAE, R² | `modelling.py` |
| 6. Tracking | Logs runs, metrics, plots and serialised models to MLflow | `mlflow_tracking.py` |

All constants (BigQuery table, columns, hyperparameters, split) live in one place: `Functions/config.py`.

---

## Project structure

```
NYC_Taxi/
├── NYC_Taxi2.ipynb            # Main notebook (orchestrator)
├── Functions/
│   ├── config.py              # BQ project, columns, hyperparameters
│   ├── data_loader.py         # BigQuery loading
│   ├── pre_processing.py      # Types, NA imputation, outliers
│   ├── feature_engineering.py # Temporal features, encoding, split
│   ├── modelling.py           # Build, train, evaluate
│   └── mlflow_tracking.py     # MLflow logging helpers
├── plots_*/                   # True-vs-predicted plots and metrics summary
├── cleanup_mlruns.sh          # Removes old MLflow runs
└── requirements.txt
```

---

## Getting started

### Prerequisites

- [Miniconda](https://docs.conda.io/en/latest/miniconda.html) or Anaconda
- [Google Cloud SDK](https://cloud.google.com/sdk/docs/install) (`gcloud`)
- A Google Cloud project with the BigQuery API enabled

### 1. Authenticate with Google Cloud

```bash
gcloud auth login                         # sign in
gcloud auth application-default login     # credentials used by the Python client
gcloud config set project <your-project-id>
bq ls bigquery-public-data:new_york_taxi_trips   # should list tlc_yellow_trips_2022
```

Set the same project id in `BQ_PROJECT` inside `Functions/config.py`.

> `google.auth.exceptions.DefaultCredentialsError` means the `application-default login` step was skipped.

### 2. Create the environment

```bash
conda create -n NYC_Taxi python=3.11 -y
conda activate NYC_Taxi
pip install -r requirements.txt
pip install db_dtypes mlflow xgboost lightgbm
python -m ipykernel install --user --name NYC_Taxi --display-name "Python (NYC_Taxi)"
```

`db_dtypes` is needed by the BigQuery client to parse some column types into pandas.

### 3. Run

Open `NYC_Taxi2.ipynb`, select the `NYC_Taxi` kernel and run all cells.

### 4. Compare runs in MLflow

```bash
mlflow ui          # then open http://localhost:5000
bash cleanup_mlruns.sh   # optional: remove old runs
```

Each run logs RMSE, MAE and R², the model hyperparameters, true-vs-predicted plots and the serialised model. The parent run shows the best model and its RMSE.
