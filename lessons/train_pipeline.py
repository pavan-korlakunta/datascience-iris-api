import json
from pathlib import Path

import joblib
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score

ARTIFACTS = Path("artifacts")
ARTIFACTS.mkdir(exist_ok=True)

data = load_iris(as_frame=True)
X = data.data
y = data.target

model = LogisticRegression(max_iter=200)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(model, X, y, cv=cv, scoring="accuracy")

model.fit(X, y)
joblib.dump(model, ARTIFACTS / "model.joblib")

metrics = {
    "model": "LogisticRegression",
    "cv_folds": 5,
    "scores": scores.tolist(),
    "mean": float(scores.mean()),
    "std": float(scores.std()),
}

(ARTIFACTS / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

print("Saved:", ARTIFACTS / "model.joblib")
print("Saved:", ARTIFACTS / "metrics.json")
print("CV mean:", metrics["mean"])
