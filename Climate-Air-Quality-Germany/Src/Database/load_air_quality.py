import json
import sys
from pathlib import Path
from sqlalchemy import text

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from Src.Database.database_connection import get_database_engine


DATA_DIR = PROJECT_ROOT / "Data" / "Raw" / "Air_Quality"


def load_air_quality():

    engine = get_database_engine()

    files = list(
        DATA_DIR.glob("*_2015-01-01_2025-12-31.json")
    )

    insert_query = text("""
        INSERT INTO fact_air_quality_hourly (
            city_id,
            observation_time,
            pm10,
            pm2_5,
            nitrogen_dioxide,
            ozone
        )
        SELECT
            city_id,
            :observation_time,
            :pm10,
            :pm2_5,
            :nitrogen_dioxide,
            :ozone
        FROM dim_city
        WHERE city_name = :city_name
        ON CONFLICT (city_id, observation_time)
        DO UPDATE SET
            pm10 = EXCLUDED.pm10,
            pm2_5 = EXCLUDED.pm2_5,
            nitrogen_dioxide = EXCLUDED.nitrogen_dioxide,
            ozone = EXCLUDED.ozone;
    """)

    total_records = 0

    try:

        with engine.begin() as connection:

            for file_path in files:

                city_name = file_path.name.split(
                    "_air_quality_"
                )[0]

                with open(file_path, "r", encoding="utf-8") as file:
                    data = json.load(file)

                hourly = data["hourly"]

                records = []

                for i in range(len(hourly["time"])):

                    records.append({
                        "city_name": city_name,
                        "observation_time": hourly["time"][i],
                        "pm10": hourly["pm10"][i],
                        "pm2_5": hourly["pm2_5"][i],
                        "nitrogen_dioxide": hourly["nitrogen_dioxide"][i],
                        "ozone": hourly["ozone"][i]
                    })

                connection.execute(insert_query, records)

                total_records += len(records)

                print(
                    f"Loaded {city_name}: "
                    f"{len(records)} records"
                )

        print("\nAir-quality loading completed!")
        print("Files processed:", len(files))
        print("Total records processed:", total_records)

    except Exception as error:
        print("Air-quality loading failed:", error)

    finally:
        engine.dispose()

if __name__ == "__main__":
    load_air_quality()
    