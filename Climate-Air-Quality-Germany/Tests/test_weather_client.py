import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from Src.Extract.weather_client import create_weather_session
from dotenv import load_dotenv
import os

load_dotenv()

API_URL = os.getenv("WEATHER_API_URL")

params = {
    "latitude": 48.7758,
    "longitude": 9.1829,
    "start_date": "2025-01-01",
    "end_date": "2025-01-07",
    "daily": "temperature_2m_mean",
    "timezone": "Europe/Berlin"
}

session = create_weather_session()

response = session.get(API_URL, params=params, timeout=(10, 60))

print("Status Code:", response.status_code)

response.raise_for_status()

data = response.json()

print("City: Stuttgart")
print("Records:", len(data["daily"]["time"]))
print("Dates:", data["daily"]["time"])
print("Mean Temperatures:", data["daily"]["temperature_2m_mean"])