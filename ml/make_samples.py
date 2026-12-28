"""Write three real test-engine payloads (last 30 cycles) to api/samples/ for demos and tests."""
import json

from ml.common import ROOT, load_fd
from ml.predictor import RULPredictor

OUT = ROOT / "api" / "samples"


def payload(g, unit, sensors, window):
    rows = g.sort_values("cycle").tail(window)
    readings = []
    for _, r in rows.iterrows():
        item = {"cycle": int(r["cycle"])}
        item.update({s: round(float(r[s]), 4) for s in sensors})
        readings.append(item)
    return {"engine_id": f"engine-{unit}", "readings": readings}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    _, test, rul = load_fd("FD001")
    pred = RULPredictor()

    status = {u: pred.predict(g)["status"] for u, g in test.groupby("unit")}
    warning_unit = next(u for u, s in status.items() if s == "warning")
    picks = {"critical": 76, "healthy": 65, "warning": warning_unit}

    for label, unit in picks.items():
        g = test[test["unit"] == unit]
        data = payload(g, unit, pred.sensors, pred.window)
        (OUT / f"{label}.json").write_text(json.dumps(data, indent=1))
        true_rul = int(rul["RUL"].iloc[unit - 1])
        print(f"{label:<9} engine {unit}: {len(data['readings'])} readings, true RUL {true_rul}, "
              f"predicted status {status[unit]}")


if __name__ == "__main__":
    main()