import pandas as pd
import mysql.connector
from dotenv import load_dotenv
import os

load_dotenv()

# Load the enriched dataset (real RM values, unscaled, unencoded - not the model-ready version)
df = pd.read_csv('ml_pipeline/data/final_enriched_rental_data.csv')

print(f"Loaded {len(df)} rows")
print(df.columns.tolist())

# Connect to your local MySQL database
conn = mysql.connector.connect(
    host='localhost',
    user='root',
    password=os.getenv('MYSQL_PASSWORD'),
    database='rental_prediction_db'
)
cursor = conn.cursor()

insert_query = """
INSERT INTO properties (
    prop_name, location, property_type, rooms, bathroom, parking,
    size_sqft, furnished, monthly_rent, coordinates,
    dist_to_mall_km, dist_to_transit_km, dist_to_school_km, dist_to_hospital_km, region
) VALUES (
    %s, %s, %s, %s, %s, %s, %s, %s, %s,
    ST_GeomFromText(%s, 4326),
    %s, %s, %s, %s, %s
)
"""

rows_inserted = 0
for _, row in df.iterrows():
    point_wkt = f"POINT({row['latitude']} {row['longitude']})"
    values = (
        row['prop_name'], row['location'], row['property_type'],
        int(row['rooms']), int(row['bathroom']), int(row['parking']),
        float(row['size']), row['furnished'], float(row['monthly_rent']),
        point_wkt,
        float(row['dist_to_mall_km']), float(row['dist_to_transit_km']),
        float(row['dist_to_school_km']), float(row['dist_to_hospital_km']),
        row['region']
    )
    cursor.execute(insert_query, values)
    rows_inserted += 1
    if rows_inserted % 2000 == 0:
        print(f"Inserted {rows_inserted} rows...")

conn.commit()
print(f"\nDone. Total rows inserted: {rows_inserted}")

cursor.close()
conn.close()