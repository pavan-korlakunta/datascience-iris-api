import joblib
import pandas as pd

model = joblib.load("artifacts/iris_logreg.joblib")

# A "new flower" example (same 4 features the model was trained on)
new_x = pd.DataFrame(
    [
        {
            "sepal length (cm)": 5.1,
            "sepal width (cm)": 3.5,
            "petal length (cm)": 1.4,
            "petal width (cm)": 0.2,
        }
    ]
)

pred = model.predict(new_x)[0]
proba = model.predict_proba(new_x)[0]

print("Predicted class:", pred)
print("Probabilities [class0, class1, class2]:", proba)
