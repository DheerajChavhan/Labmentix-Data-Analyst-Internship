CREATE TABLE IF NOT EXISTS dim_city (
    city_id SERIAL PRIMARY KEY,
    city_name VARCHAR(100) NOT NULL UNIQUE,
    state_name VARCHAR(100) NOT NULL,
    latitude DECIMAL(9, 6) NOT NULL,
    longitude DECIMAL(9, 6) NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS fact_weather (
    weather_id BIGSERIAL PRIMARY KEY,
    city_id INTEGER NOT NULL,
    weather_date DATE NOT NULL,
    temperature_mean NUMERIC(5, 2),
    temperature_max NUMERIC(5, 2),
    temperature_min NUMERIC(5, 2),
    precipitation_sum NUMERIC(8, 2),

    CONSTRAINT fk_weather_city
        FOREIGN KEY (city_id)
        REFERENCES dim_city(city_id),

    CONSTRAINT uq_city_weather_date
        UNIQUE (city_id, weather_date)
);

CREATE TABLE IF NOT EXISTS fact_air_quality_hourly (

    air_quality_id BIGSERIAL PRIMARY KEY,

    city_id INTEGER NOT NULL,

    observation_time TIMESTAMP NOT NULL,

    pm10 NUMERIC(8, 2),

    pm2_5 NUMERIC(8, 2),

    nitrogen_dioxide NUMERIC(8, 2),

    ozone NUMERIC(8, 2),

    CONSTRAINT fk_air_quality_city
        FOREIGN KEY (city_id)
        REFERENCES dim_city(city_id),

    CONSTRAINT uq_city_observation_time
        UNIQUE (city_id, observation_time)

);