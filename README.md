# Predictive Maintenance: RUL Prediction on NASA C-MAPSS

Predicts the remaining useful life (RUL) of turbofan engines from sensor data. The goal is an end-to-end system: a trained model, an API, and a dashboard, with experiments tracked in MLflow.

## Status
- Done: exploratory analysis, RUL labels, XGBoost baseline, ablation study, MLflow tracking, GRU / LSTM / 1D-CNN comparison
- In progress: prediction intervals and SHAP explanations
- Planned: FastAPI service, React dashboard, alerts
- Done: … final model packaged
- Done: … FastAPI service

## Dataset
NASA C-MAPSS turbofan engine degradation simulation (FD001-FD004), from the NASA Ames Prognostics Data Repository (Saxena & Goebel), obtained via Kaggle. Place the files in `data/raw/`. The data is not included in this repo.

Current experiments use FD001 (100 training engines, 100 test engines, one operating condition, one fault mode).

## Method
- **Label:** RUL = last cycle of the engine minus the current cycle, capped at 125.
- **Sensors:** 14 of 21 kept; sensors with standard deviation below 0.01 were dropped as constant.
- **Features (XGBoost):** rolling mean, standard deviation and slope of each sensor over the last 30 cycles (backward-looking only, so no future information leaks).
- **Sequence models (GRU, LSTM, 1D-CNN):** windows of the last 30 cycles of the 14 sensors, standardised using only the training engines of each fold.
- **Validation:** 5-fold cross-validation grouped by engine, so no engine appears in both train and validation. Early stopping for the neural models uses 15% of the training engines.
- **Test evaluation:** the last observed cycle of each test engine, against the true RUL from `RUL_FD001.txt` (also capped at 125).
- **Metrics:** RMSE and the NASA asymmetric score (late predictions are penalised more). Lower is better for both.
- Configurations are chosen by cross-validation RMSE, not by test score.

## Results so far (FD001)

| Model | Window | Slope | CV RMSE | Test RMSE | NASA score |
|---|---|---|---|---|---|
| Median baseline | n/a | n/a | n/a | 49.20 | n/a |
| XGBoost | 10 | no | 18.95 | 18.55 | 1357 |
| XGBoost | 20 | yes | 15.52 | 15.57 | 443 |
| **XGBoost (final)** | 30 | yes | 13.20 | 13.11 | 257 |
| GRU | 30 | n/a | 12.96 | 14.03 | 383 |
| LSTM | 30 | n/a | 13.97 | 14.61 | 368 |
| 1D-CNN | 30 | n/a | 15.32 | 13.69 | 333 |

Longer windows help when the slope feature is used. XGBoost with rolling features was chosen as the final model: tied with the best neural model on cross-validation (GRU 12.96 vs 13.20, within the fold standard deviation of about 0.6), best on the test set, and much cheaper to train (minutes, versus about an hour on CPU for the GRU and LSTM).

![MLflow run comparison](docs/mlflow_compare.png)

![MLflow run details](docs/mlflow_run_details.png)

## Uncertainty and explanations
Each prediction comes with an 80% interval (calibrated on out-of-fold errors, binned by predicted RUL) and SHAP-based top factors that say which sensors drove it. On the FD001 test set the intervals cover 79% of engines, with an average width of 27.4 cycles (14.8 cycles for engines predicted within 50 cycles of failure).

![RUL predictions with intervals](docs/rul_intervals.png)

## Final model
The final model (XGBoost, 30-cycle window with slope features) is stored in `models/` with its interval calibration and a model card (`models/MODEL_CARD.md`). `ml/predictor.py` wraps it:

```python
from ml.predictor import RULPredictor
result = RULPredictor().predict(recent_readings_of_one_engine)
# {'rul': 7.0, 'rul_low': 2.0, 'rul_high': 11.0, 'health_score': 6,
#  'status': 'critical', 'top_factors': [...]}
```
The predictor reproduces the notebook results exactly (test RMSE 13.11, interval coverage 79%).

## API
A FastAPI service wraps the final model.

```
python -m uvicorn api.main:app --reload
```
Then open http://127.0.0.1:8000/docs for the interactive documentation.

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | service check |
| GET | `/model-info` | model metadata, required sensors, thresholds, metrics |
| GET | `/samples/{critical,warning,healthy}` | ready-to-send request bodies from real test engines |
| POST | `/predict` | recent readings of one engine in; RUL, 80% interval, health score, status and top factors out |

Invalid input (missing sensors, non-numeric values, duplicate cycles, empty list) is rejected with HTTP 422 and a readable message. Prediction takes a few milliseconds per request.

![API documentation](docs/api_docs.png)

## Tests
```
python -m pytest tests -v
```

## Project structure
```
predictive-maintenance/
├── data/raw/             # C-MAPSS files (not tracked)
├── docs/                 # screenshots and plots
├── models/               # final model, interval calibration, metadata, model card
│   ├── xgb_rul_fd001.json
│   ├── interval_calibration.json
│   ├── metadata.json
│   └── MODEL_CARD.md
├── ml/
│   ├── common.py         # data loading, features, metrics
│   ├── sequences.py      # sliding windows for sequence models
│   ├── models.py         # GRU, LSTM and 1D-CNN models
│   ├── training.py       # training loop with early stopping
│   ├── export_final.py   # copies the final model into models/ and writes metadata
│   ├── predictor.py      # RULPredictor: RUL, interval, health score, status, explanation
│   └── make_samples.py  # writes the sample payloads
├── notebooks/
│   ├── 01_eda.ipynb                # exploration
│   ├── 02_labels.ipynb             # RUL labels, sensor selection
│   ├── 03_baseline.ipynb           # XGBoost baseline
│   ├── 04_ablation.ipynb           # window size and slope study
│   ├── 05_mlflow_xgb.ipynb         # tracked XGBoost runs
│   ├── 06_sequences.ipynb          # windows and leakage check
│   ├── 07_gru.ipynb                # GRU with grouped CV
│   ├── 08_architectures.ipynb      # LSTM and 1D-CNN comparison
│   ├── 09_uncertainty_shap.ipynb   # prediction intervals and SHAP
│   └── 10_final_model.ipynb        # verifies the packaged predictor
├── api/
│   ├── main.py           # FastAPI service
│   ├── client_demo.py    # calls the running API with sample engines
│   └── samples/          # real test-engine request bodies (critical, warning, healthy)
├── client/               # planned: React dashboard
└── requirements.txt
```

## Setup (Windows)
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```
Then put the C-MAPSS files in `data/raw/` and open the notebooks in order.

## Experiment tracking
Runs are logged with MLflow (parameters, metrics, model file, test predictions). To view them:
```
mlflow ui --backend-store-uri sqlite:///mlflow.db
```
Then open http://127.0.0.1:5000. Local tracking files (`mlflow.db`, `mlruns/`, `ml/artifacts/`) are not committed.

## Final model
The final model (XGBoost, 30-cycle window with slope features) is stored in `models/` with its interval calibration and a model card (`models/MODEL_CARD.md`). `ml/predictor.py` wraps it:

```python
from ml.predictor import RULPredictor
result = RULPredictor().predict(recent_readings_of_one_engine)
# {"rul": 6.6, "rul_low": 1.9, "rul_high": 11.3, "health_score": 5,
#  "status": "critical", "top_factors": [{"feature": "s3_mean", "effect_cycles": -14.8, ...}, ...]}
```
The predictor reproduces the research results (test RMSE 13.11, interval coverage 79%). On the test set, none of the 28 engines with 40 or fewer cycles left was labelled healthy.

![API prediction for a critical engine](docs/api_docs.png)

![API rejecting invalid input with 422](docs/api_422.png)

## Roadmap
- [x] EDA and RUL labels
- [x] XGBoost baseline and ablation
- [x] MLflow tracking
- [x] GRU / LSTM / 1D-CNN comparison
- [X] Uncertainty estimates (prediction intervals)
- [X] SHAP explanations
- [X] FastAPI prediction service
- [ ] React dashboard and alerts
- [ ] Tests, Docker, CI
- [ ] Harder datasets (FD002-FD004)