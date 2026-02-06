import joblib
import pandas as pd

model = joblib.load("artifacts/model.joblib")

new_x = pd.DataFrame(
    [
        {
            "sepal length (cm)": 6.2,
            "sepal width (cm)": 2.8,
            "petal length (cm)": 4.8,
            "petal width (cm)": 1.8,
        }
    ]
)

pred = model.predict(new_x)[0]
proba = model.predict_proba(new_x)[0]

print("Predicted class:", pred)
print("Probabilities:", proba)
