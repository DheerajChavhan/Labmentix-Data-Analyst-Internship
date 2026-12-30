import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from sqlalchemy import text
from Config.cities import CITIES
from Src.Database.database_connection import get_database_engine

def load_cities():

    engine = get_database_engine()

    query = text("""
        INSERT INTO dim_city (
            city_name,
            state_name,
            latitude,
            longitude
        )
        VALUES (
            :city,
            :state,
            :latitude,
            :longitude
        )
        ON CONFLICT (city_name)
        DO UPDATE SET
            state_name = EXCLUDED.state_name,
            latitude = EXCLUDED.latitude,
            longitude = EXCLUDED.longitude;
    """)

    try:
        with engine.begin() as connection:
            connection.execute(query, CITIES)

        print(f"Successfully loaded {len(CITIES)} cities into dim_city!")

    except Exception as error:
        print("City loading failed:", error)

    finally:
        engine.dispose()

if __name__ == "__main__":
    load_cities()