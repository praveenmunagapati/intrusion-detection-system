"""Send network flows to a running CloudIDS-Fusion API to generate live prediction logs.

  python -m monitoring.simulate_traffic --url http://localhost:8000 --n 200
  python -m monitoring.simulate_traffic --url http://localhost:8000 --n 200 --drift
"""
import argparse
import json
import random

import httpx
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--drift", action="store_true")
    args = ap.parse_args()

    rng = random.Random(0)
    meta = json.load(open("data/prepared/meta.json"))
    test = pd.read_csv("data/prepared/test.csv")
    feat_cols = meta["feature_cols"]
    records = test[feat_cols].to_dict(orient="records")

    with httpx.Client(base_url=args.url, timeout=15) as c:
        for _ in range(args.n):
            rec = dict(rng.choice(records))
            if args.drift:
                if "sbytes" in rec:
                    rec["sbytes"] = float(rec["sbytes"]) * rng.uniform(8.0, 25.0) + 50000.0
                if "rate" in rec:
                    rec["rate"] = float(rec["rate"]) * rng.uniform(5.0, 15.0) + 80000.0
                if "smean" in rec:
                    rec["smean"] = float(rec["smean"]) * rng.uniform(3.0, 8.0) + 400.0
                if "src_bytes" in rec:
                    rec["src_bytes"] = float(rec["src_bytes"]) * rng.uniform(10.0, 40.0) + 25000.0
            r = c.post("/predict", json={"features": rec})
            r.raise_for_status()
    print(f"sent {args.n} {'drifted ' if args.drift else ''}flows to {args.url}")


if __name__ == "__main__":
    main()
