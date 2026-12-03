"""Synthetic healthcare claims generator (no real PHI).

Fraud patterns injected:
  * upcoding        - high-level E/M codes billed far above the provider norm
  * duplicate bills - same patient/provider/procedure/date billed again
  * unbundling      - many procedure lines on a single claim
  * phantom billing - high volume of claims from a single provider in one day
"""
import numpy as np
import pandas as pd

PROCEDURES = {
    "99211": 45, "99212": 75, "99213": 110, "99214": 165, "99215": 230,
    "80053": 40, "85025": 25, "71046": 120, "93000": 60, "97110": 55,
}
SPECIALTIES = ["General", "Cardiology", "Orthopedics", "Pathology", "Physio"]


def generate_claims(n_claims=5000, n_providers=60, n_patients=1500,
                    fraud_rate=0.05, seed=42):
    rng = np.random.default_rng(seed)
    codes = list(PROCEDURES)
    provider_ids = [f"PRV{i:04d}" for i in range(n_providers)]
    provider_spec = {p: rng.choice(SPECIALTIES) for p in provider_ids}
    dates = pd.to_datetime("2025-01-01") + pd.to_timedelta(
        rng.integers(0, 365, n_claims), unit="D")

    df = pd.DataFrame({
        "claim_id": [f"CLM{i:07d}" for i in range(n_claims)],
        "patient_id": rng.choice([f"PAT{i:05d}" for i in range(n_patients)], n_claims),
        "provider_id": rng.choice(provider_ids, n_claims),
        "procedure_code": rng.choice(codes, n_claims,
                                     p=[.18, .15, .2, .12, .03, .08, .08, .05, .06, .05]),
        "service_date": dates,
        "num_lines": rng.integers(1, 4, n_claims),
        "patient_age": rng.integers(1, 95, n_claims),
    })
    df["specialty"] = df["provider_id"].map(provider_spec)
    base = df["procedure_code"].map(PROCEDURES)
    df["billed_amount"] = (base * df["num_lines"] * rng.normal(1.0, 0.1, n_claims)).round(2)
    df["is_fraud"] = 0
    df["fraud_type"] = "none"

    n_fraud = int(n_claims * fraud_rate)
    idx = rng.choice(n_claims, n_fraud, replace=False)
    kinds = rng.choice(["upcoding", "duplicate", "unbundling", "phantom"], n_fraud)
    for i, kind in zip(idx, kinds):
        df.loc[i, ["is_fraud", "fraud_type"]] = [1, kind]
        if kind == "upcoding":
            df.loc[i, "procedure_code"] = "99215"
            df.loc[i, "billed_amount"] = round(df.loc[i, "billed_amount"] * rng.uniform(3, 6), 2)
        elif kind == "unbundling":
            df.loc[i, "num_lines"] = int(rng.integers(8, 15))
            df.loc[i, "billed_amount"] = round(df.loc[i, "billed_amount"] * rng.uniform(4, 8), 2)
        elif kind == "phantom":
            df.loc[i, "provider_id"] = "PRV9999"
            df.loc[i, "service_date"] = pd.Timestamp("2025-06-15")
            df.loc[i, "billed_amount"] = round(df.loc[i, "billed_amount"] * rng.uniform(1.5, 3), 2)
        elif kind == "duplicate":
            src = df.sample(1, random_state=int(rng.integers(0, 1_000_000))).iloc[0]
            for col in ["patient_id", "provider_id", "procedure_code", "service_date",
                        "billed_amount", "num_lines"]:
                df.loc[i, col] = src[col]
    return df
