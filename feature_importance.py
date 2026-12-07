import pandas as pd

df = pd.read_csv("data/clean/subscribers_clean.csv")

corr = df.corr(numeric_only=True)["churned"].sort_values(ascending=False)

print(corr)