import pandas as pd

df = pd.read_csv("data/clean/subscribers_clean.csv")

# Revenue at risk from churned customers
high_risk = df[df["churned"] == 1]

revenue_at_risk = high_risk["monthly_recharge_inr"].sum()

print("High-risk customers:", len(high_risk))
print("Revenue at Risk (INR):", round(revenue_at_risk, 2))