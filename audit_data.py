import pandas as pd

subs = pd.read_csv("data/raw/subscribers.csv")
rech = pd.read_csv("data/raw/recharges.csv")

print("Subscribers shape:", subs.shape)
print("Recharges shape:", rech.shape)

print("\nMissing Values")
print(subs.isnull().sum())

print("\nDuplicate Subscriber Rows")
print(subs.duplicated().sum())

print("\nDuplicate Recharge Rows")
print(rech.duplicated().sum())

print("\nUnique Auto Renew Values")
print(subs["auto_renew"].unique())

print("\nUnique City Values (first 20)")
print(subs["city"].unique()[:20])

print("\nInvalid Ages")
print(subs[(subs["age"] < 18) | (subs["age"] > 100)][["subscriber_id","age"]])

print("\nRecharge Status Values")
print(rech["status"].unique())