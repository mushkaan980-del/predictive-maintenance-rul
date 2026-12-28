"""Call the running API with the three sample engines and a few invalid requests."""
import copy
import time

import requests

BASE = "http://127.0.0.1:8000"


def main():
    print(requests.get(f"{BASE}/health").json(), "\n")

    for name in ["critical", "warning", "healthy"]:
        payload = requests.get(f"{BASE}/samples/{name}").json()
        t0 = time.time()
        r = requests.post(f"{BASE}/predict", json=payload)
        ms = 1000 * (time.time() - t0)
        body = r.json()
        print(f"{name:<9} HTTP {r.status_code} | RUL {body['rul']} ({body['rul_low']}-{body['rul_high']}) "
              f"| health {body['health_score']} | {body['status']} | {ms:.0f} ms")
        print("          top factor:", body["top_factors"][0])

    print("\nInvalid requests (all should be rejected with 422):")
    base = requests.get(f"{BASE}/samples/healthy").json()
    cases = {"empty readings": {"engine_id": "x", "readings": []},
             "missing sensor fields": {"engine_id": "x", "readings": [{"cycle": 1, "s2": 1.0}]}}
    text = copy.deepcopy(base)
    text["readings"][0]["s4"] = "abc"
    cases["text instead of a number"] = text
    dup = copy.deepcopy(base)
    dup["readings"][1]["cycle"] = dup["readings"][0]["cycle"]
    cases["duplicate cycle numbers"] = dup
    for label, payload in cases.items():
        r = requests.post(f"{BASE}/predict", json=payload)
        print(f"  {label:<26} HTTP {r.status_code}")


if __name__ == "__main__":
    main()