import pandas as pd
from sklearn.datasets import load_iris

data = load_iris(as_frame=True)
df = data.frame  # a table of the dataset (features + target)

print("Rows, Columns:", df.shape)
print("\nFirst 5 rows:")
print(df.head())

print("\nSummary (mean/std/min/max):")
print(df.describe())

print("\nTarget counts (species as numbers):")
print(df["target"].value_counts())
