import json
from pathlib import Path

from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score

data = load_iris(as_frame=True)
X = data.data
y = data.target

model = LogisticRegression(max_iter=200)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(model, X, y, cv=cv, scoring="accuracy")

metrics = {
    "cv_folds": 5,
    "scores": scores.tolist(),
    "mean": float(scores.mean()),
    "std": float(scores.std()),
}

Path("artifacts").mkdir(exist_ok=True)
Path("artifacts/metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
print("Saved metrics to artifacts/metrics.json")
