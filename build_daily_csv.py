"""Rebuild the daily table from the five GIOŚ archives and the ERA5 CSV."""

from argparse import ArgumentParser
from datetime import datetime
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
import requests
from openpyxl import load_workbook


def download(url, path):
    if path.exists():
        return
    print("Downloading", path.name, flush=True)
    temp = path.with_suffix(".part")
    with requests.get(url, stream=True, timeout=90) as response:
        response.raise_for_status()
        with temp.open("wb") as file:
            for chunk in response.iter_content(1024 * 1024):
                file.write(chunk)
    temp.replace(path)


def download_sources(folder):
    folder.mkdir(parents=True, exist_ok=True)
    archives = {2021: 486, 2022: 524, 2023: 564, 2024: 582, 2025: 644}
    for year, number in archives.items():
        url = f"https://powietrze.gios.gov.pl/pjp/archives/downloadFile/{number}"
        download(url, folder / f"GIOS-{year}.zip")
    weather_url = (
        "https://archive-api.open-meteo.com/v1/archive?latitude=52.219298&longitude=21.004724"
        "&start_date=2021-01-01&end_date=2025-12-31&daily=temperature_2m_mean,wind_speed_10m_mean,rain_sum"
        "&models=era5&timezone=Etc%2FGMT-1&format=csv"
    )
    download(weather_url, folder / "Open-Meteo-ERA5-2021-2025.csv")


def read_year(folder, year):
    """Find our station by code and calculate daily PM10 and hourly coverage."""
    station = "MzWarAlNiepo"
    archive_path = folder / f"GIOS-{year}.zip"
    member = f"{year}_PM10_1g.xlsx"
    with ZipFile(archive_path) as archive:
        corrupt_member = archive.testzip()
        if corrupt_member is not None:
            raise ValueError(f"{archive_path.name}: damaged {corrupt_member}")
        original = archive.read(member)

    workbook = load_workbook(BytesIO(original), read_only=True, data_only=True)
    try:
        sheet = workbook.active
        rows = sheet.values
        headers = [next(rows) for _ in range(6)]
        station_columns = [column for column, code in enumerate(headers[1]) if code == station]
        if len(station_columns) != 1:
            raise ValueError(f"{member}: expected one column for {station}, got {station_columns}")
        column = station_columns[0]
        if [row[column] for row in headers[2:]] != ["PM10", "1g", "ug/m3", f"{station}-PM10-1g"]:
            raise ValueError(f"{member}: unexpected measurement metadata")
        daily_inputs = [(row[0], row[column]) for row in rows if isinstance(row[0], datetime)]
    finally:
        workbook.close()

    hourly = pd.DataFrame(daily_inputs, columns=["hour_ending", "pm10_ug_m3"])
    expected_hours = pd.date_range(f"{year}-01-01 01:00", f"{year + 1}-01-01 00:00", freq="h")
    rounded_hours = hourly["hour_ending"].dt.round("h")
    drift = (hourly["hour_ending"] - rounded_hours).dt.total_seconds().abs()
    if drift.max() >= 60 or not pd.DatetimeIndex(rounded_hours).equals(expected_hours):
        raise ValueError(f"{member}: timestamp order or coverage differs from the hourly calendar")
    hourly["hour_ending"] = rounded_hours
    readings = pd.to_numeric(hourly["pm10_ug_m3"], errors="coerce")
    unparsed = hourly.loc[readings.isna() & hourly["pm10_ug_m3"].notna(), "pm10_ug_m3"]
    if not unparsed.empty:
        raise ValueError(f"{member}: unexplained measurement values {set(unparsed)}")
    if (readings < 0).any():
        raise ValueError(f"{member}: negative PM10 measurement")
    hourly["pm10_ug_m3"] = readings
    # Each timestamp closes the preceding hour, including midnight.
    hourly["date"] = (hourly["hour_ending"] - pd.Timedelta(hours=1)).dt.normalize()
    return hourly.groupby("date", as_index=False).agg(
        pm10_ug_m3=("pm10_ug_m3", "mean"), pm10_hours=("pm10_ug_m3", "count"))


def build_daily_csv(folder):
    years = [read_year(folder, year) for year in range(2021, 2026)]
    air = pd.concat(years, ignore_index=True)

    # Keep low-coverage dates in the calendar with an empty mean.
    air.loc[air["pm10_hours"] < 18, "pm10_ug_m3"] = float("nan")

    weather_path = folder / "Open-Meteo-ERA5-2021-2025.csv"
    weather_meta = pd.read_csv(weather_path, nrows=1).iloc[0]
    if weather_meta["utc_offset_seconds"] != 3600 or weather_meta["timezone"] != "Etc/GMT-1":
        raise ValueError("Weather timestamps must use fixed UTC+1")
    weather_names = {
        "time": "date",
        "temperature_2m_mean (°C)": "temperature_c",
        "wind_speed_10m_mean (km/h)": "wind_kmh",
        "rain_sum (mm)": "rain_mm",
    }
    weather = pd.read_csv(weather_path, skiprows=3, parse_dates=["time"]).rename(columns=weather_names)
    if list(weather.columns) != list(weather_names.values()):
        raise ValueError("Unexpected Open-Meteo CSV columns or units")

    expected_days = pd.date_range("2021-01-01", "2025-12-31", freq="D")
    if not pd.DatetimeIndex(air["date"]).equals(expected_days) or not pd.DatetimeIndex(weather["date"]).equals(expected_days):
        raise ValueError("Source dates do not align with the full daily calendar")
    daily = air.merge(weather, on="date", how="inner", validate="one_to_one")
    features = ["temperature_c", "wind_kmh", "rain_mm"]
    if daily[features].isna().any().any():
        raise ValueError("Missing weather measurement")
    if (daily[["wind_kmh", "rain_mm"]] < 0).any().any():
        raise ValueError("Negative wind speed or rain")
    usable = daily[["pm10_ug_m3", *features]].notna().all(axis=1)
    if usable.sum() < 700 or daily.loc[usable, "date"].dt.year.nunique() < 2:
        raise ValueError("Dataset is below the project's minimum coverage")
    rounded_pm10 = daily["pm10_ug_m3"].round(5)
    if not daily["pm10_ug_m3"].gt(50).equals(rounded_pm10.gt(50)):
        raise ValueError("Rounding changed the PM10 threshold label")
    daily["pm10_ug_m3"] = rounded_pm10

    output = folder / "warsaw_pm10_weather_2021_2025.csv"
    daily.to_csv(output, index=False, date_format="%Y-%m-%d", lineterminator="\n")
    return output


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Folder with the five ZIP files and ERA5 CSV")
    parser.add_argument("--download", action="store_true", help="Download missing sources first")
    args = parser.parse_args()
    reference = Path(__file__).resolve().parent / "data" / "warsaw_pm10_weather_2021_2025.csv"
    if args.folder.resolve() == reference.parent:
        parser.error("Use a separate folder to keep the project CSV unchanged.")
    if args.download:
        download_sources(args.folder)
    output = build_daily_csv(args.folder)
    print(f"Saved {output}")
    if reference.exists() and not output.samefile(reference):
        if not pd.read_csv(output).equals(pd.read_csv(reference)):
            raise SystemExit("The rebuilt data differs from the project CSV.")
        print("All daily values match the project CSV.")
