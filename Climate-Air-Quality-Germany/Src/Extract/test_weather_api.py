import sys
from pathlib import Path

# Add project root to Python import path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))

import requests
from dotenv import load_dotenv
import os
from Config.cities import CITIES

# Load project configuration
load_dotenv()

# API endpoint
API_URL = os.getenv("WEATHER_API_URL")

# Select Stuttgart
city = CITIES[0]

# Request parameters
params = {
    "latitude": city["latitude"],
    "longitude": city["longitude"],
    "start_date": "2025-01-01",
    "end_date": "2025-01-07",
    "daily": [
        "temperature_2m_mean",
        "temperature_2m_max",
        "temperature_2m_min",
        "precipitation_sum"
    ],
    "timezone": "Europe/Berlin"
}

# Send API request
response = requests.get(API_URL, params=params, timeout=30)

print("Status Code:", response.status_code)

# Check response
response.raise_for_status()

data = response.json()

print("City:", city["city"])
print("Coordinates:", data["latitude"], data["longitude"])
print("Timezone:", data["timezone"])
print("\nWeather Data:")

for i, date in enumerate(data["daily"]["time"]):
    print(
        date,
        "Mean:", data["daily"]["temperature_2m_mean"][i],
        "Max:", data["daily"]["temperature_2m_max"][i],
        "Min:", data["daily"]["temperature_2m_min"][i],
        "Precipitation:", data["daily"]["precipitation_sum"][i]
    )