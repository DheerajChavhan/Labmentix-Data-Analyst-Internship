import os
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL


# Project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Load environment variables
load_dotenv(PROJECT_ROOT / ".env")


def get_database_engine():

    database_url = URL.create(
        drivername="postgresql+psycopg2",
        username=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD"),
        host=os.getenv("DB_HOST"),
        port=int(os.getenv("DB_PORT")),
        database=os.getenv("DB_NAME")
    )

    engine = create_engine(
        database_url,
        pool_pre_ping=True
    )

    return engine


def test_database_connection():

    engine = get_database_engine()

    try:
        with engine.connect() as connection:
            result = connection.execute(
                text("SELECT current_database();")
            )

            print("Connected database:", result.scalar())
            print("PostgreSQL connection successful!")

    except Exception as error:
        print("Database connection failed:", error)

    finally:
        engine.dispose()


if __name__ == "__main__":
    test_database_connection()