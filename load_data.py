import sqlite3
import pandas as pd

#1.Read the CSV file from your Data folder
csv_path = "data/heart_disease_uci.csv"
df = pd.read_csv(csv_path)
print(f"Loaded {len(df)} rows and {len(df.columns)} columns from CSV.")

#2. Create a local SQLite database file(or connect to)
conn = sqlite3.connect("heart.db")

#3. Save the DAtaframe to the SQLite table named 'patients'
df.to_sql("patients", conn, if_exists="replace", index=False)
print("successfully saved data to table 'patients' in heart.db.")

#4.Run quick SQL query to verify it worked
query = "SELECT id, age, sex, dataset, num FROM patients LIMIT 5;"
preview = pd.read_sql_query(query, conn)
print("\nFirst 5 rows from SQLite:")
print(preview)

#5. Close the database connection
conn.close()