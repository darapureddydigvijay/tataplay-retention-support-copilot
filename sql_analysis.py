import sqlite3
import pandas as pd

conn = sqlite3.connect("tataplay.db")

query = """
SELECT
    payment_mode,
    COUNT(*) AS customers,
    ROUND(AVG(churned) * 100, 2) AS churn_rate
FROM subscribers
GROUP BY payment_mode
ORDER BY churn_rate DESC
"""

result = pd.read_sql(query, conn)

print(result)

conn.close()