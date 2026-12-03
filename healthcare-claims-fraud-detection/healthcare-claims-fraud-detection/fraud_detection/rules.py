"""Transparent business rules - explainable first line of defence."""
import pandas as pd


def apply_rules(d: pd.DataFrame) -> pd.DataFrame:
    flags = pd.DataFrame(index=d.index)
    flags["rule_duplicate"] = d["duplicate_count"] > 0
    flags["rule_upcoding"] = (d["is_high_level_code"] == 1) & (d["amount_vs_provider_ratio"] > 2.5)
    flags["rule_unbundling"] = d["num_lines"] >= 8
    flags["rule_phantom_volume"] = d["provider_claims_per_day"] >= 15
    flags["rule_hits"] = flags.sum(axis=1)
    return flags
