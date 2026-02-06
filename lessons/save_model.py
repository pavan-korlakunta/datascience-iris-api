from pathlib import Path

import joblib
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression

data = load_iris(as_frame=True)
X = data.data
y = data.target

model = LogisticRegression(max_iter=200)
model.fit(X, y)

artifacts = Path("artifacts")
artifacts.mkdir(exist_ok=True)

joblib.dump(model, artifacts / "iris_logreg.joblib")
print("Saved model to artifacts/iris_logreg.joblib")
