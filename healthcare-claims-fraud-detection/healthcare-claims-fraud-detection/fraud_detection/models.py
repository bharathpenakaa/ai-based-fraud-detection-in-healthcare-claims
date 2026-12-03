"""Supervised (RandomForest) + unsupervised (IsolationForest) models."""
import joblib
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.preprocessing import StandardScaler


class FraudModel:
    def __init__(self, contamination=0.05, seed=42):
        self.scaler = StandardScaler()
        self.clf = RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                          random_state=seed, n_jobs=-1)
        self.iso = IsolationForest(n_estimators=200, contamination=contamination,
                                   random_state=seed)

    def fit(self, X, y):
        Xs = self.scaler.fit_transform(X)
        self.clf.fit(Xs, y)
        self.iso.fit(Xs)
        return self

    def score(self, X, w_sup=0.7):
        """Blend of supervised probability and normalised anomaly score (0-1)."""
        Xs = self.scaler.transform(X)
        p = self.clf.predict_proba(Xs)[:, 1]
        a = -self.iso.score_samples(Xs)
        a = (a - a.min()) / (a.max() - a.min() + 1e-9)
        return w_sup * p + (1 - w_sup) * a

    def save(self, path):
        joblib.dump(self, path)

    @staticmethod
    def load(path):
        return joblib.load(path)
