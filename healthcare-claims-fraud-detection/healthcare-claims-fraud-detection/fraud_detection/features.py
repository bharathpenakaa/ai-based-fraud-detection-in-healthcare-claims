"""Feature engineering for claims data."""
import numpy as np
import pandas as pd

FEATURES = [
    "billed_amount", "num_lines", "patient_age", "amount_per_line",
    "provider_mean_amount", "amount_vs_provider_ratio", "provider_claims_per_day",
    "duplicate_count", "is_high_level_code", "patient_provider_visits",
]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["amount_per_line"] = d["billed_amount"] / d["num_lines"].clip(lower=1)
    d["provider_mean_amount"] = d.groupby("provider_id")["billed_amount"].transform("mean")
    d["amount_vs_provider_ratio"] = d["billed_amount"] / d["provider_mean_amount"].replace(0, np.nan)
    d["provider_claims_per_day"] = d.groupby(
        ["provider_id", "service_date"])["claim_id"].transform("count")
    d["duplicate_count"] = d.groupby(
        ["patient_id", "provider_id", "procedure_code", "service_date"])["claim_id"].transform("count") - 1
    d["is_high_level_code"] = d["procedure_code"].astype(str).isin(["99214", "99215"]).astype(int)
    d["patient_provider_visits"] = d.groupby(["patient_id", "provider_id"])["claim_id"].transform("count")
    d[FEATURES] = d[FEATURES].fillna(0)
    return d
