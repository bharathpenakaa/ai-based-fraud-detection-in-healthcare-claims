"""CLI:  python main.py train   |   python main.py score --input data/claims.csv"""
import argparse
import os

import pandas as pd

from fraud_detection.data_generator import generate_claims
from fraud_detection.models import FraudModel
from fraud_detection.pipeline import score_claims, train_and_evaluate

MODEL_PATH = "models/fraud_model.joblib"


def main():
    ap = argparse.ArgumentParser(description="AI-Based Fraud Detection in Healthcare Claims")
    ap.add_argument("command", choices=["generate", "train", "score"])
    ap.add_argument("--input", default="data/claims.csv")
    ap.add_argument("--output", default="data/scored_claims.csv")
    ap.add_argument("--threshold", type=float, default=0.5)
    a = ap.parse_args()
    os.makedirs("data", exist_ok=True)
    os.makedirs("models", exist_ok=True)

    if a.command == "generate":
        generate_claims().to_csv(a.input, index=False)
        print(f"Synthetic claims written to {a.input}")
    elif a.command == "train":
        df = pd.read_csv(a.input, parse_dates=["service_date"]) if os.path.exists(a.input) else None
        _, m = train_and_evaluate(df, a.threshold, MODEL_PATH)
        print(m["report"])
        print("Confusion matrix:", m["confusion_matrix"])
        print(f"PR-AUC: {m['pr_auc']:.3f}\nModel saved to {MODEL_PATH}")
    else:
        df = pd.read_csv(a.input, parse_dates=["service_date"])
        res = score_claims(df, FraudModel.load(MODEL_PATH), a.threshold)
        res.to_csv(a.output, index=False)
        print(f"{int(res['flagged'].sum())} of {len(res)} claims flagged -> {a.output}")
        print(res.head(10)[["claim_id", "provider_id", "billed_amount", "fraud_score", "rule_hits"]])


if __name__ == "__main__":
    main()
