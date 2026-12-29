import os
import sys
import json
from pathlib import Path
import pandas as pd
from dotenv import load_dotenv

# Project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))

# Load environment variables
load_dotenv(PROJECT_ROOT / ".env")

# API configuration
API_URL = os.getenv("AIR_QUALITY_API_URL")
START_DATE = os.getenv("START_DATE")
END_DATE = os.getenv("END_DATE")

# Import city configuration and API client
from Config.cities import CITIES
from Src.Extract.air_quality_client import create_air_quality_session

# Create API session
session = create_air_quality_session()

def extract_air_quality(city, start_date=START_DATE, end_date=END_DATE):

    params = {
        "latitude": city["latitude"],
        "longitude": city["longitude"],
        "start_date": start_date,
        "end_date": end_date,
        "hourly": "pm10,pm2_5,nitrogen_dioxide,ozone",
        "timezone": "Europe/Berlin"
    }

    try:
        response = session.get(
            API_URL,
            params=params,
            timeout=120
        )

        response.raise_for_status()

        return response.json()

    except Exception as error:
        print(f"Error extracting air quality for {city['city']}: {error}")
        return None
    
def air_quality_to_dataframe(city, air_quality_data):

    hourly_data = air_quality_data["hourly"]

    df = pd.DataFrame({
        "datetime": pd.to_datetime(hourly_data["time"]),
        "pm10": hourly_data["pm10"],
        "pm2_5": hourly_data["pm2_5"],
        "nitrogen_dioxide": hourly_data["nitrogen_dioxide"],
        "ozone": hourly_data["ozone"],
        "city": city["city"],
        "state": city["state"]
    })

    return df

def save_raw_air_quality(city, air_quality_data, start_date=START_DATE, end_date=END_DATE):

    raw_folder = PROJECT_ROOT / "Data" / "Raw" / "Air_Quality"

    raw_folder.mkdir(parents=True, exist_ok=True)

    filename = (
        f"{city['city']}_air_quality_"
        f"{start_date}_{end_date}.json"
    )

    file_path = raw_folder / filename

    with open(file_path, "w", encoding="utf-8") as file:
        json.dump(air_quality_data, file, indent=4)

    print(f"Raw air-quality data saved: {file_path}")

def validate_air_quality_data(air_quality_data):

    if "hourly" not in air_quality_data:
        raise ValueError("Missing hourly data")

    hourly = air_quality_data["hourly"]

    required_fields = [
        "time",
        "pm10",
        "pm2_5",
        "nitrogen_dioxide",
        "ozone"
    ]

    for field in required_fields:
        if field not in hourly:
            raise ValueError(f"Missing field: {field}")

    lengths = [len(hourly[field]) for field in required_fields]

    if len(set(lengths)) != 1:
        raise ValueError("Hourly arrays have different lengths")

    pollutant_fields = [
        "pm10",
        "pm2_5",
        "nitrogen_dioxide",
        "ozone"
    ]

    for field in pollutant_fields:
        for value in hourly[field]:
            if value is not None and value < 0:
                raise ValueError(f"Negative value found in {field}")

    print("Air quality data validation passed!")

    return True    

def main():

    successful_cities = []
    failed_cities = []

    for city in CITIES:

        print(f"\nExtracting air quality for {city['city']}...")

        air_quality_data = extract_air_quality(city)

        if air_quality_data is None:
            failed_cities.append(city["city"])
            continue

        try:
            validate_air_quality_data(air_quality_data)

            save_raw_air_quality(city, air_quality_data)

            successful_cities.append(city["city"])

        except Exception as error:
            print(f"Validation failed for {city['city']}: {error}")
            failed_cities.append(city["city"])

    print("\n" + "=" * 50)
    print("AIR QUALITY EXTRACTION SUMMARY")
    print("=" * 50)

    print(f"Successful cities: {len(successful_cities)}")
    print(f"Failed cities: {len(failed_cities)}")

    if failed_cities:
        print("Failed city names:", failed_cities)

    print("=" * 50)


if __name__ == "__main__":
    main()