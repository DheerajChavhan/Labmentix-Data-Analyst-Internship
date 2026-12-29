import os
import sys
from pathlib import Path
import requests
import pandas as pd
from dotenv import load_dotenv
import json

# Locate project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))

# Load environment variables
load_dotenv(PROJECT_ROOT / ".env")

from Config.cities import CITIES
from Src.Extract.weather_client import create_weather_session

# API configuration
API_URL = os.getenv("WEATHER_API_URL")
START_DATE = os.getenv("START_DATE")
END_DATE = os.getenv("END_DATE")

# Create reusable API session
session = create_weather_session()

def extract_weather(city, start_date=START_DATE, end_date=END_DATE):

    """
    Extract daily historical weather data for a given city.
    """

    params = {
        "latitude": city["latitude"],
        "longitude": city["longitude"],
        "start_date": start_date,
        "end_date": end_date,
        "daily": [
            "temperature_2m_mean",
            "temperature_2m_max",
            "temperature_2m_min",
            "precipitation_sum"
        ],
        "timezone": "Europe/Berlin"
    }

    try:
        response = session.get(
            API_URL,
            params=params,
            timeout=(10, 60)
        )

        response.raise_for_status()

        data = response.json()

        print(f"Successfully extracted weather for {city['city']}")

        return data

    except requests.exceptions.RequestException as error:

        print(f"Failed to extract weather for {city['city']}: {error}")

        return None

       
def weather_to_dataframe(city, weather_data):

    """
    Convert raw weather API response into a Pandas DataFrame.
    """

    daily_data = weather_data["daily"]

    df = pd.DataFrame({
        "date": daily_data["time"],
        "temperature_mean": daily_data["temperature_2m_mean"],
        "temperature_max": daily_data["temperature_2m_max"],
        "temperature_min": daily_data["temperature_2m_min"],
        "precipitation": daily_data["precipitation_sum"]       
    })
    df["date"] = pd.to_datetime(df["date"])
    df["city"] = city["city"]
    df["state"] = city["state"]

    return df
    
def save_raw_weather(city, weather_data):

    """
    Save the original weather API response as a JSON file.
    """

    output_dir = PROJECT_ROOT / "Data" / "Raw" / "Weather"
    output_dir.mkdir(parents=True, exist_ok=True)

    start_date = weather_data["daily"]["time"][0]
    end_date = weather_data["daily"]["time"][-1]

    file_path = output_dir / f"{city['city']}_weather_{start_date}_{end_date}.json"

    with open(file_path, "w", encoding="utf-8") as file:
        json.dump(weather_data, file, indent=4)

    print(f"Raw weather data saved: {file_path}")
    
def validate_weather_data(weather_data):

    """
    Validate the structure and consistency of weather API data.
    """

    required_fields = [
        "time",
        "temperature_2m_mean",
        "temperature_2m_max",
        "temperature_2m_min",
        "precipitation_sum"
    ]

    if "daily" not in weather_data:
        raise ValueError("Missing daily weather data")

    daily_data = weather_data["daily"]

    for field in required_fields:
        if field not in daily_data:
            raise ValueError(f"Missing field: {field}")

    lengths = [
        len(daily_data[field])
        for field in required_fields
    ]

    if len(set(lengths)) != 1:
        raise ValueError("Weather data arrays have inconsistent lengths")

        # Check logical temperature consistency
    for minimum, maximum in zip(
        daily_data["temperature_2m_min"],
        daily_data["temperature_2m_max"]
    ):
        if minimum > maximum:
            raise ValueError("Minimum temperature cannot exceed maximum temperature")

    # Check precipitation values
    for precipitation in daily_data["precipitation_sum"]:
        if precipitation is not None and precipitation < 0:
            raise ValueError("Precipitation cannot be negative")
        
    print("Weather data validation passed!")

    return True

if __name__ == "__main__":

    test_start_date = "2015-01-01"
    test_end_date = "2025-12-31"

    successful_cities = []
    failed_cities = []

    for city in CITIES:

        print(f"\nProcessing: {city['city']}")

        weather_data = extract_weather(
            city=city,
            start_date=test_start_date,
            end_date=test_end_date
        )

        if weather_data:

            try:
                validate_weather_data(weather_data)

                save_raw_weather(city, weather_data)

                weather_df = weather_to_dataframe(
                    city,
                    weather_data
                )

                successful_cities.append(city["city"])

                print("Records:", len(weather_df))

            except (ValueError, KeyError) as error:

                failed_cities.append(city["city"])

                print("Validation failed:", error)

        else:

            failed_cities.append(city["city"])

    print("\n" + "=" * 40)
    print("EXTRACTION SUMMARY")
    print("=" * 40)

    print("Total cities:", len(CITIES))
    print("Successful:", len(successful_cities))
    print("Failed:", len(failed_cities))

    print("\nSuccessful cities:", successful_cities)
    print("Failed cities:", failed_cities)