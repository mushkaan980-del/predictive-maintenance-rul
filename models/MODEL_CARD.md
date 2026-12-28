# Model card: RUL predictor (FD001)

**Intended use:** estimate the remaining useful life (in cycles) of a turbofan engine from its last 30 cycles of sensor readings, with an uncertainty interval and an explanation, to support maintenance planning. Portfolio/demo project, not a certified safety system.

**Model:** XGBoost regressor on 56 features: for each of 14 sensors, the value, and its rolling mean, standard deviation and slope over the last 30 cycles. Target: RUL capped at 125 cycles.

**Data:** NASA C-MAPSS FD001 (simulated turbofan run-to-failure data; 100 training engines, 100 test engines, one operating condition, one fault mode).

**Performance (test set, last observed cycle of each of the 100 test engines):**
- RMSE 13.11 cycles, NASA score 257.08 (median-prediction baseline: RMSE 49.20)
- Cross-validated RMSE 13.20 (+/- 0.56, 5 folds grouped by engine)

**Uncertainty:** 80% prediction interval from out-of-fold errors, binned by predicted RUL. Test coverage 79% (100 engines, so about +/-4 points of noise); mean width 27.4 cycles, 14.8 cycles for engines predicted within 50 cycles of failure.

**Status rule:** computed from the lower end of the interval: critical if <= 15 cycles, warning if <= 40, otherwise healthy.

**Limitations**
- Trained and tested on one simulated dataset and one operating condition; no evidence it transfers to real machines or other fault modes.
- Predictions above 125 cycles are not distinguished (RUL is capped).
- Intervals were calibrated on all training cycles and evaluated on only 100 test engines, so the coverage figure is approximate.
- SHAP explanations show what the model relies on, not physical causes; features from the same sensor share credit.
- Thresholds for alerts are placeholders and have not been tuned to a real maintenance cost.

**Alert quality (100 test engines, status from the lower end of the interval):** of the 28 engines with 40 or fewer cycles left, none was labelled healthy (13 critical, 15 warning). Of the 72 engines with more than 40 cycles left, 67 were healthy and 5 raised a warning. Small sample; thresholds not tuned.