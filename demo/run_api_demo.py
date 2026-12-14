"""Send five individual sample requests to a running FastAPI service."""
from __future__ import annotations

import json
import os
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
BASE_URL = os.environ.get("CHURN_API_URL", "http://127.0.0.1:8000")
REQUESTS_PATH = ROOT / "demo" / "sample_requests.json"
RESULTS_PATH = ROOT / "demo" / "api_demo_results.json"


def main() -> None:
    customers = json.loads(REQUESTS_PATH.read_text(encoding="utf-8"))
    if len(customers) < 5:
        raise SystemExit("At least five sample customers are required.")
    results = []
    for customer in customers[:5]:
        response = requests.post(
            f"{BASE_URL}/predict",
            params={"top_n": 1},
            json={"customers": [customer]},
            timeout=30,
        )
        response.raise_for_status()
        payload = response.json()
        if payload["count"] != 1 or len(payload["customers"]) != 1:
            raise RuntimeError(f"Unexpected API response: {payload}")
        results.append({
            "request_customer_id": customer["customer_id"],
            "http_status": response.status_code,
            "response": payload,
        })
    batch_response = requests.post(
        f"{BASE_URL}/predict",
        params={"top_n": 5},
        json={"customers": customers[:5]},
        timeout=30,
    )
    batch_response.raise_for_status()
    batch_payload = batch_response.json()
    scores = [row["churn_probability"] for row in batch_payload["customers"]]
    if len(scores) != 5 or scores != sorted(scores, reverse=True):
        raise RuntimeError(f"Batch ranking is not sorted by risk: {batch_payload}")
    demo = {
        "individual_requests": results,
        "batch_ranking_request": {
            "http_status": batch_response.status_code,
            "response": batch_payload,
        },
    }
    RESULTS_PATH.write_text(json.dumps(demo, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(demo, indent=2))


if __name__ == "__main__":
    main()
