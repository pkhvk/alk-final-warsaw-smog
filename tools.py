"""Validate the joined daily measurements and prepare the model's target."""

from pathlib import Path

import pandas as pd


def load_data(include_calendar=False):
    """Read the daily CSV and return a clean table for the charts and models."""
    data_path = Path(__file__).resolve().parent / "data" / "warsaw_pm10_weather_2021_2025.csv"
    measurements = ["pm10_ug_m3", "pm10_hours", "temperature_c", "wind_kmh", "rain_mm"]
    data = pd.read_csv(data_path, usecols=["date", *measurements])

    # Parse the dates and measurements before checking coverage.
    data["date"] = pd.to_datetime(data["date"], format="%Y-%m-%d", errors="coerce")
    data[measurements] = data[measurements].apply(pd.to_numeric, errors="coerce")

    # The calendar also shows dates with too few readings for a daily mean.
    if include_calendar:
        calendar = data.dropna(subset=["date"]).drop_duplicates().set_index("date").sort_index()

    # Exclude incomplete days from the analysis.
    data = data.replace([float("inf"), float("-inf")], float("nan")).dropna()

    # Keep valid readings from days with at least 18 hours of PM10 data.
    valid_hours = data["pm10_hours"].isin(range(18, 25))
    valid_amounts = data[["pm10_ug_m3", "wind_kmh", "rain_mm"]].ge(0).all(axis=1)
    valid_temperature = data["temperature_c"].gt(-273.15)
    data = data.loc[valid_hours & valid_amounts & valid_temperature].drop_duplicates()

    # Each day needs one set of readings.
    if data["date"].duplicated().any():
        raise ValueError("The CSV has conflicting readings for the same date.")
    data = data.sort_values("date").reset_index(drop=True)

    # Add the calendar columns and the label for the smog model.
    data["pm10_hours"] = data["pm10_hours"].astype(int)
    data["month"] = data["date"].dt.month
    data["day_of_week"] = data["date"].dt.day_name()
    data["heating_season"] = data["month"].isin([10, 11, 12, 1, 2, 3])
    data["smog_day"] = data["pm10_ug_m3"].gt(50).astype(int)
    if include_calendar:
        calendar["pm10_ug_m3"] = data.set_index("date")["pm10_ug_m3"]
        return data, calendar
    return data
