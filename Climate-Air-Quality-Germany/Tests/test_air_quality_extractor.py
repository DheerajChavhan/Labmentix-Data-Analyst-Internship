import sys
from pathlib import Path

import pytest

# Add project root to Python path BEFORE importing Src
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from Src.Extract.air_quality_extractor import validate_air_quality_data


@pytest.fixture
def valid_air_quality_data():
    return {
        "hourly": {
            "time": [
                "2025-01-01T00:00",
                "2025-01-01T01:00"
            ],
            "pm10": [25.6, 21.0],
            "pm2_5": [23.0, 19.3],
            "nitrogen_dioxide": [34.2, 28.8],
            "ozone": [28.0, 50.0]
        }
    }
    
def test_missing_hourly_data():
    with pytest.raises(ValueError, match="Missing hourly data"):
        validate_air_quality_data({})    

def test_valid_air_quality_data(valid_air_quality_data):
    assert validate_air_quality_data(valid_air_quality_data) is True
    
def test_missing_pollutant_field(valid_air_quality_data):
    del valid_air_quality_data["hourly"]["pm10"]

    with pytest.raises(ValueError, match="Missing field: pm10"):
        validate_air_quality_data(valid_air_quality_data)    
        
def test_mismatched_array_lengths(valid_air_quality_data):
    valid_air_quality_data["hourly"]["pm10"].pop()

    with pytest.raises(ValueError, match="Hourly arrays have different lengths"):
        validate_air_quality_data(valid_air_quality_data)       
        
def test_negative_pollutant_value(valid_air_quality_data):
    valid_air_quality_data["hourly"]["pm10"][0] = -5

    with pytest.raises(ValueError, match="Negative value found in pm10"):
        validate_air_quality_data(valid_air_quality_data)        

def test_none_pollutant_values_allowed(valid_air_quality_data):
    valid_air_quality_data["hourly"]["pm10"][0] = None

    assert validate_air_quality_data(valid_air_quality_data) is True        