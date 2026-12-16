# Warsaw PM10 and weather data

The CSV has one row per day from 1 January 2021 through 31 December 2025. It combines measurements from the Warsaw monitoring station on al. Niepodległości (MzWarAlNiepo) with ERA5 weather from Open-Meteo. The station is next to a major road, so its readings describe this location.

## PM10

We used the `PM10_1g` Excel file inside each annual GIOŚ archive. The first six rows contain metadata. The station code is in row 2 and the measurement code `MzWarAlNiepo-PM10-1g` is in row 6. The station column changes between files. In the 2025 workbook it is column CG.

The measurements are in µg/m³. The [GIOŚ archive](https://powietrze.gios.gov.pl/pjp/archives) specifies CET (UTC+1) for the ZIP files. Hourly times mark the end of each hour, so a reading at midnight belongs to the day that just ended. The 2025 workbook’s timestamps gradually drift up to 43.79 seconds past the marked hour. Rounding them to the nearest hour restores the full sequence of unique hourly timestamps.

We averaged PM10 for each day with at least 18 readings. The CSV keeps all calendar days and leaves PM10 blank on the 13 days with fewer than 18 readings. The `pm10_hours` column records the number of readings used to check coverage. For the project’s smog label, the cutoff is daily PM10 strictly above 50 µg/m³.

## Weather

We requested daily mean temperature at 2 m, mean wind speed at 10 m and total rainfall. The query uses the station coordinates (52.219298, 21.004724) and a fixed UTC+1 day to match the GIOŚ archive. Open-Meteo returned ERA5 grid coordinates 52.25, 21.0. We joined the two sources by date. Weather is present for every day.

| Year | Calendar days | Usable days | Days without a daily PM10 value |
| --- | ---: | ---: | ---: |
| 2021 | 365 | 361 | 4 |
| 2022 | 365 | 364 | 1 |
| 2023 | 365 | 361 | 4 |
| 2024 | 366 | 366 | 0 |
| 2025 | 365 | 361 | 4 |
| Total | 1,826 | 1,813 | 13 |

After excluding days with blank PM10, the planned split has 1,452 training days in 2021–2024 and 361 test days in 2025.

## Files and sources

- [Daily CSV](warsaw_pm10_weather_2021_2025.csv). The columns give the date, PM10 in µg/m³, valid PM10 hours, temperature in °C, wind in km/h and rain in mm.
- Źródło danych: GIOŚ - EKOINFONET. [Station metadata](https://powietrze.gios.gov.pl/pjp/current/station_details/info/530) · [2021 archive](https://powietrze.gios.gov.pl/pjp/archives/downloadFile/486) · [2022 archive](https://powietrze.gios.gov.pl/pjp/archives/downloadFile/524) · [2023 archive](https://powietrze.gios.gov.pl/pjp/archives/downloadFile/564) · [2024 archive](https://powietrze.gios.gov.pl/pjp/archives/downloadFile/582) · [2025 archive](https://powietrze.gios.gov.pl/pjp/archives/downloadFile/644) · [GIOŚ reuse terms](https://powietrze.gios.gov.pl/pjp/content/terms_of_service).
- ERA5 data from the Copernicus Climate Change Service, accessed through [Open-Meteo](https://open-meteo.com/en/docs/historical-weather-api). [Exact CSV query](https://archive-api.open-meteo.com/v1/archive?latitude=52.219298&longitude=21.004724&start_date=2021-01-01&end_date=2025-12-31&daily=temperature_2m_mean,wind_speed_10m_mean,rain_sum&models=era5&timezone=Etc%2FGMT-1&format=csv) · [Open-Meteo data terms](https://open-meteo.com/en/terms).
