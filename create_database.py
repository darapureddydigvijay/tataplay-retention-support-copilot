import pandas as pd
import sqlite3

conn = sqlite3.connect("tataplay.db")

subs = pd.read_csv("data/clean/subscribers.csv")
rech = pd.read_csv("data/clean/recharges.csv")

subs.to_sql("subscribers", conn, if_exists="replace", index=False)
rech.to_sql("recharges", conn, if_exists="replace", index=False)

conn.commit()
conn.close()

print("Database created successfully!")