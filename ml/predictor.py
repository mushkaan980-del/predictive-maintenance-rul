"""Final RUL predictor: one engine's recent readings in, RUL + interval + health + explanation out."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from ml.common import ROOT, add_features, feature_names

MODELS_DIR = ROOT / "models"


class RULPredictor:
    def __init__(self, models_dir=MODELS_DIR):
        models_dir = Path(models_dir)
        meta = json.loads((models_dir / "metadata.json").read_text())
        calib = json.loads((models_dir / "interval_calibration.json").read_text())

        self.sensors = meta["sensors"]
        self.window = int(meta["window"])
        self.cap = float(meta["cap"])
        self.critical = float(meta["thresholds"]["critical_rul"])
        self.warning = float(meta["thresholds"]["warning_rul"])
        self.features = feature_names(self.sensors, use_slope=True)

        self.edges = np.array(calib["edges"], dtype=float)
        self.low = np.array(calib["low_offsets"], dtype=float)
        self.high = np.array(calib["high_offsets"], dtype=float)

        self.model = xgb.XGBRegressor()
        self.model.load_model(models_dir / "xgb_rul_fd001.json")

    def _interval(self, pred):
        b = int(np.digitize(pred, self.edges))
        lo = float(np.clip(pred + self.low[b], 0, self.cap))
        hi = float(np.clip(pred + self.high[b], 0, self.cap))
        return lo, hi

    def _status(self, rul_low):
        """Status is based on the cautious (lower) end of the interval."""
        if rul_low <= self.critical:
            return "critical"
        if rul_low <= self.warning:
            return "warning"
        return "healthy"

    def predict(self, readings: pd.DataFrame, top_k=3) -> dict:
        """readings: recent history of ONE engine, with a 'cycle' column and the sensor columns."""
        missing = [c for c in ["cycle"] + self.sensors if c not in readings.columns]
        if missing:
            raise ValueError(f"missing columns: {missing}")

        df = readings.sort_values("cycle").tail(self.window).copy()
        df["unit"] = 1
        row = add_features(df, self.sensors, self.window, use_slope=True).tail(1)[self.features]

        pred = float(np.clip(self.model.predict(row)[0], 0, self.cap))
        lo, hi = self._interval(pred)

        contribs = self.model.get_booster().predict(xgb.DMatrix(row), pred_contribs=True)[0][:-1]
        top = np.argsort(-np.abs(contribs))[:top_k]
        factors = [{
            "feature": self.features[i],
            "value": round(float(row.iloc[0, i]), 3),
            "effect_cycles": round(float(contribs[i]), 1),
            "direction": "towards failure" if contribs[i] < 0 else "healthier",
        } for i in top]

        return {
            "cycle": int(df["cycle"].iloc[-1]),
            "cycles_used": int(len(df)),
            "rul": round(pred, 1),
            "rul_low": round(lo, 1),
            "rul_high": round(hi, 1),
            "health_score": int(round(100 * pred / self.cap)),
            "status": self._status(lo),
            "top_factors": factors,
        }