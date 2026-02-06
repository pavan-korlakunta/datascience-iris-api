import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris

data = load_iris(as_frame=True)
df = data.frame

plt.scatter(df["sepal length (cm)"], df["petal length (cm)"], c=df["target"])
plt.xlabel("sepal length (cm)")
plt.ylabel("petal length (cm)")
plt.title("Iris scatter plot (colored by target)")
plt.show()
