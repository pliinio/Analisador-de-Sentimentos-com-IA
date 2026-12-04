import pandas as pd

df = pd.read_csv("data/processed/reviews_preprocessed.csv")

print(df.shape)
print(df.head())
print(df["sentimento"].value_counts())