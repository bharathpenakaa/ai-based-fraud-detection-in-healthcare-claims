"""Train / evaluate / score pipeline."""
import pandas as pd
from sklearn.metrics import classification_report, precision_recall_curve, auc, confusion_matrix
from sklearn.model_selection import train_test_split

from .data_generator import generate_claims
from .features import FEATURES, build_features
from .models import FraudModel
from .rules import apply_rules


def train_and_evaluate(df=None, threshold=0.5, model_path="models/fraud_model.joblib"):
    df = generate_claims() if df is None else df
    d = build_features(df)
    X, y = d[FEATURES], d["is_fraud"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)

    model = FraudModel().fit(Xtr, ytr)
    scores = model.score(Xte)
    pred = (scores >= threshold).astype(int)

    prec, rec, _ = precision_recall_curve(yte, scores)
    metrics = {
        "pr_auc": auc(rec, prec),
        "report": classification_report(yte, pred, digits=3, zero_division=0),
        "confusion_matrix": confusion_matrix(yte, pred).tolist(),
    }
    model.save(model_path)
    return model, metrics


def score_claims(df: pd.DataFrame, model: FraudModel, threshold=0.5) -> pd.DataFrame:
    d = build_features(df)
    out = df.copy()
    out["fraud_score"] = model.score(d[FEATURES]).round(4)
    rules = apply_rules(d)
    out = out.join(rules)
    out["flagged"] = ((out["fraud_score"] >= threshold) | (out["rule_hits"] > 0)).astype(int)
    return out.sort_values("fraud_score", ascending=False)
