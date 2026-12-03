# AI-Based Fraud Detection in Healthcare Claims

A simple base project that detects potentially fraudulent healthcare claims by combining
transparent business rules, a supervised Random Forest, and an unsupervised Isolation Forest.
All data is synthetic (no PHI).

## Structure
```
main.py                     CLI (generate / train / score)
fraud_detection/
  data_generator.py         synthetic claims with injected fraud patterns
  features.py               feature engineering
  rules.py                  explainable rules (duplicate, upcoding, unbundling, phantom volume)
  models.py                 RandomForest + IsolationForest blended score
  pipeline.py               train, evaluate, score
tests/test_pipeline.py      pytest tests
```

## Quick start
```bash
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
python main.py generate        # creates data/claims.csv
python main.py train           # trains + prints metrics, saves models/fraud_model.joblib
python main.py score           # writes data/scored_claims.csv with fraud_score, rule flags
pytest
```

## How it works
1. **Features** - amount per line, provider-relative amount, claims per provider per day,
   duplicate count, high-level code flag, patient-provider visit count.
2. **Rules** - explainable flags for duplicate billing, upcoding, unbundling, phantom volume.
3. **Models** - final score = 0.7 x RandomForest probability + 0.3 x normalised anomaly score.
4. **Output** - a claim is flagged if score >= threshold or any rule fires; results sorted by risk.

## Extending
Plug in real 837 claims data (CSV with the same columns), add ICD-10/CPT validity checks,
try XGBoost, add SHAP explanations, or expose `score_claims` via FastAPI.
