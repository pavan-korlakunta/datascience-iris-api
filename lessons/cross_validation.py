from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score

data = load_iris(as_frame=True)
X = data.data
y = data.target

model = LogisticRegression(max_iter=200)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(model, X, y, cv=cv, scoring="accuracy")

print("CV accuracy scores:", scores)
print("Mean accuracy:", scores.mean())
print("Std dev:", scores.std())
