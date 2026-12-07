import pandas as pd
from sklearn.cluster import KMeans

df = pd.read_csv("data/clean/subscribers_clean.csv")

features = df[
    [
        "tenure_months",
        "monthly_recharge_inr",
        "hours_watched_per_week",
        "support_calls_90d"
    ]
]

kmeans = KMeans(
    n_clusters=4,
    random_state=42,
    n_init=10
)

df["cluster"] = kmeans.fit_predict(features)

print(df["cluster"].value_counts())

df.to_csv(
    "outputs/customer_segments.csv",
    index=False
)

print("Segmentation completed.")