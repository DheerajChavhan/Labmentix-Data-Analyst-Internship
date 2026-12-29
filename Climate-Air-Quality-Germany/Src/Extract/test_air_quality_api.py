import os
import sys
from pathlib import Path
import requests
from dotenv import load_dotenv

# Add project root to Python path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))

# Load environment variables
load_dotenv(PROJECT_ROOT / ".env")

# API configuration
API_URL = os.getenv("AIR_QUALITY_API_URL")

START_DATE = "2015-01-01"
END_DATE = "2025-12-31"

# Stuttgart coordinates
LATITUDE = 48.7758
LONGITUDE = 9.1829

# API request parameters
params = {
    "latitude": LATITUDE,
    "longitude": LONGITUDE,
    "start_date": START_DATE,
    "end_date": END_DATE,
    "hourly": "pm10,pm2_5,nitrogen_dioxide,ozone",
    "timezone": "Europe/Berlin"
}

# Send API request
response = requests.get(API_URL, params=params, timeout=60)

print("Status Code:", response.status_code)
print("Requested URL:", response.url)

# Convert response into JSON
data = response.json()

# Display available response sections
print("\nResponse Keys:", data.keys())

# Display hourly data variables
print("\nHourly Variables:", data["hourly"].keys())

# Display timezone
print("\nTimezone:", data["timezone"])

# Display number of hourly records
print("\nTotal Hourly Records:", len(data["hourly"]["time"]))

# Display first 5 records
print("\nFirst 5 Records:")

for i in range(5):
    print({
        "time": data["hourly"]["time"][i],
        "pm10": data["hourly"]["pm10"][i],
        "pm2_5": data["hourly"]["pm2_5"][i],
        "nitrogen_dioxide": data["hourly"]["nitrogen_dioxide"][i],
        "ozone": data["hourly"]["ozone"][i]
    })

# Check missing values in each pollutant
print("\nMissing Value Analysis:")

for variable in ["pm10", "pm2_5", "nitrogen_dioxide", "ozone"]:
    missing = sum(value is None for value in data["hourly"][variable])

    print(
        f"{variable}: "
        f"{missing} missing out of {len(data['hourly'][variable])}"
    )