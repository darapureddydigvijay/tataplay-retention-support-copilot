import sqlite3
import pandas as pd

conn = sqlite3.connect("tataplay.db")

query = """
SELECT
    auto_renew,
    COUNT(*) AS customers,
    ROUND(AVG(churned) * 100, 2) AS churn_rate
FROM subscribers
GROUP BY auto_renew
"""

result = pd.read_sql(query, conn)

print(result)

conn.close()