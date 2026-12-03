from fraud_detection.data_generator import generate_claims
from fraud_detection.features import FEATURES, build_features
from fraud_detection.pipeline import score_claims, train_and_evaluate


def test_generator_has_fraud():
    df = generate_claims(1000)
    assert df["is_fraud"].sum() > 0 and len(df) == 1000


def test_features_no_nan():
    d = build_features(generate_claims(500))
    assert not d[FEATURES].isna().any().any()


def test_train_and_score(tmp_path):
    df = generate_claims(2000)
    model, m = train_and_evaluate(df, model_path=str(tmp_path / "m.joblib"))
    assert m["pr_auc"] > 0.5
    out = score_claims(df, model)
    assert {"fraud_score", "flagged"} <= set(out.columns)
