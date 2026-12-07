import sqlite3
import pandas as pd

conn = sqlite3.connect("tataplay.db")

query = """
SELECT
    support_calls_90d,
    COUNT(*) AS customers,
    ROUND(AVG(churned) * 100, 2) AS churn_rate
FROM subscribers
GROUP BY support_calls_90d
ORDER BY support_calls_90d
"""

result = pd.read_sql(query, conn)

print(result)

conn.close()