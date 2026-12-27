"""Copy the final model and calibration into the tracked models/ folder and write metadata."""
import json
import shutil
from datetime import date

import xgboost

from ml.common import ROOT, CAP, load_fd, select_sensors

ART_DIR = ROOT / "ml" / "artifacts"
MODELS_DIR = ROOT / "models"
WINDOW = 30


def main():
    MODELS_DIR.mkdir(exist_ok=True)
    src_model = ART_DIR / "xgb_win30_slope.json"
    src_calib = ART_DIR / "interval_calibration.json"
    for p in (src_model, src_calib):
        if not p.exists():
            raise FileNotFoundError(f"{p} not found - run the notebook cell that creates it first")

    shutil.copy(src_model, MODELS_DIR / "xgb_rul_fd001.json")
    shutil.copy(src_calib, MODELS_DIR / "interval_calibration.json")

    train, _, _ = load_fd("FD001")
    meta = {
        "dataset": "NASA C-MAPSS FD001",
        "model": "XGBoost regressor, rolling mean/std/slope features",
        "window": WINDOW,
        "cap": CAP,
        "sensors": select_sensors(train),
        "thresholds": {"critical_rul": 15, "warning_rul": 40},
        "metrics": {"cv_rmse": 13.20, "cv_rmse_std": 0.56, "test_rmse": 13.11,
                    "test_nasa": 257.08, "interval_alpha": 0.2,
                    "interval_test_coverage": 0.79, "interval_mean_width": 27.4},
        "xgboost_version": xgboost.__version__,
        "created": date.today().isoformat(),
    }
    (MODELS_DIR / "metadata.json").write_text(json.dumps(meta, indent=2))
    print("exported to", MODELS_DIR)


if __name__ == "__main__":
    main()