# Smog in Warsaw

## Research question

When is daily PM10 highest at one monitoring station in Warsaw? How well can temperature, wind and rain predict a day when PM10 exceeds 50 µg/m³?

## Hypothesis

We expect higher PM10 during the heating season (October to March), particularly on colder days with weaker wind. We expect a model using weather to catch more high-PM10 days than a baseline that predicts the most common class.

## Data plan

We plan to use the GIOŚ station on al. Niepodległości (MzWarAlNiepo) for 2021–2025, subject to coverage at that station. We will select this station’s PM10 column from the GIOŚ Excel archive, match it by date to daily temperature, wind and rain from the Open-Meteo CSV, and save the combined CSV in `data/`. We need at least 700 usable days across at least two years. We will document the original file headers, the date conventions of both sources, and how many days are missing and how we handle them.

## Analysis plan

We will plot PM10 over time, by month and against temperature and wind. We will use a t-test to compare October–March with April–September, ANOVA to compare days of the week and correlation to examine the relationship with wind. We will use 2021–2024 for training and keep 2025 for testing. The dummy baseline, logistic regression and Keras classifier will use the same split. We will compare precision and recall. Visitors will enter tomorrow’s weather in Streamlit to see the estimated probability of PM10 exceeding 50 µg/m³. The site will also show the Keras results from our notebook.

## Proposed responsibilities

| Team member | Planned work |
| --- | --- |
| Yevhenii | Coordinate repository access, build the Streamlit site and integrate the analysis. |
| Filip | Collect and clean the source data, document missing days and prepare the charts and statistical tests. |
| Wiktor | Build and evaluate the baseline, logistic regression and Keras classifier. |

We will review each other’s work, commit our own changes and present the website together.

## Sources

- [GIOŚ measurement archive](https://powietrze.gios.gov.pl/pjp/archives)
- [GIOŚ station information](https://powietrze.gios.gov.pl/pjp/current/station_details/info/530)
- [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api)
