import pandas as pd

subs = pd.read_csv("data/raw/subscribers.csv")
rech = pd.read_csv("data/raw/recharges.csv")

# Remove duplicates
subs = subs.drop_duplicates()
rech = rech.drop_duplicates()

# Standardize auto renew values
subs["auto_renew"] = subs["auto_renew"].replace({
    "Y": "Yes",
    "yes": "Yes",
    "N": "No",
    "no": "No"
})

# Standardize recharge status
rech["status"] = rech["status"].str.lower()

# Fix invalid ages
valid_age = subs[(subs["age"] >= 18) & (subs["age"] <= 100)]["age"]
median_age = valid_age.median()

subs.loc[
    (subs["age"] < 18) | (subs["age"] > 100),
    "age"
] = median_age

# Save cleaned data
subs.to_csv("data/clean/subscribers_clean.csv", index=False)
rech.to_csv("data/clean/recharges_clean.csv", index=False)

print("Cleaning completed successfully!")
print("Subscribers:", subs.shape)
print("Recharges:", rech.shape)