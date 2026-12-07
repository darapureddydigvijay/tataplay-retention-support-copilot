import sqlite3
import pandas as pd

conn = sqlite3.connect("tataplay.db")

query = """
SELECT churned, COUNT(*) AS customers
FROM subscribers
GROUP BY churned
"""

result = pd.read_sql(query, conn)

print(result)

conn.close()