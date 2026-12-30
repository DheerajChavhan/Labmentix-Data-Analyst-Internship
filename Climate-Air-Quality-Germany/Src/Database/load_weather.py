import json
import sys
from pathlib import Path
from sqlalchemy import text

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from Src.Database.database_connection import get_database_engine

DATA_DIR = PROJECT_ROOT / "Data" / "Raw" / "Weather"

def load_weather():
    engine = get_database_engine()
    files = list(DATA_DIR.glob("*_2015-01-01_2025-12-31.json"))
    insert_query = text("""
        INSERT INTO fact_weather (
            city_id,
            weather_date,
            temperature_mean,
            temperature_max,
            temperature_min,
            precipitation_sum
        )
        SELECT
            city_id,
            :weather_date,
            :temperature_mean,
            :temperature_max,
            :temperature_min,
            :precipitation_sum
        FROM dim_city
        WHERE city_name = :city_name
        ON CONFLICT (city_id, weather_date)
        DO UPDATE SET
            temperature_mean = EXCLUDED.temperature_mean,
            temperature_max = EXCLUDED.temperature_max,
            temperature_min = EXCLUDED.temperature_min,
            precipitation_sum = EXCLUDED.precipitation_sum;
    """)

    total_records = 0

    try:

        with engine.begin() as connection:

            for file_path in files:

                city_name = file_path.name.split("_weather_")[0]

                with open(file_path, "r", encoding="utf-8") as file:
                    data = json.load(file)

                daily = data["daily"]

                records = []

                for i in range(len(daily["time"])):

                    records.append({
                        "city_name": city_name,
                        "weather_date": daily["time"][i],
                        "temperature_mean": daily["temperature_2m_mean"][i],
                        "temperature_max": daily["temperature_2m_max"][i],
                        "temperature_min": daily["temperature_2m_min"][i],
                        "precipitation_sum": daily["precipitation_sum"][i]
                    })

                connection.execute(insert_query, records)

                total_records += len(records)

                print(f"Loaded {city_name}: {len(records)} records")

        print("\nWeather loading completed!")
        print("Files processed:", len(files))
        print("Total records processed:", total_records)

    except Exception as error:
        print("Weather loading failed:", error)

    finally:
        engine.dispose()

if __name__ == "__main__":
    load_weather()