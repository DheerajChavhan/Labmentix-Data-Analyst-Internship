import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from Src.Extract.weather_extractor import validate_weather_data


@pytest.fixture
def valid_weather_data():

    return {
        "daily": {
            "time": ["2025-01-01", "2025-01-02"],
            "temperature_2m_mean": [5.2, 5.4],
            "temperature_2m_max": [11.6, 9.5],
            "temperature_2m_min": [-5.0, 0.7],
            "precipitation_sum": [0.0, 16.1]
        }
    }


def test_valid_weather_data(valid_weather_data):

    assert validate_weather_data(valid_weather_data) is True


def test_invalid_temperature(valid_weather_data):

    valid_weather_data["daily"]["temperature_2m_min"][0] = 15.0

    with pytest.raises(ValueError, match="Minimum temperature"):
        validate_weather_data(valid_weather_data)


def test_negative_precipitation(valid_weather_data):

    valid_weather_data["daily"]["precipitation_sum"][0] = -5.0

    with pytest.raises(ValueError, match="Precipitation"):
        validate_weather_data(valid_weather_data)


def test_missing_daily_data():

    with pytest.raises(ValueError, match="Missing daily"):
        validate_weather_data({})


def test_missing_required_field(valid_weather_data):

    del valid_weather_data["daily"]["temperature_2m_mean"]

    with pytest.raises(ValueError, match="Missing field"):
        validate_weather_data(valid_weather_data)