"""Smog in Warsaw. Run locally with streamlit run app.py."""

import calendar
import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

import models
from tools import load_data


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
PM10 = "pm10_ug_m3"
UNIT = "PM10 (µg/m³)"
PM10_LIMIT = 50
DEFAULT_ALERT_THRESHOLD = round(models.THRESHOLD * 100)
LABELS = {
    "temperature_c": "Mean temperature (°C)",
    "wind_kmh": "Mean wind speed (km/h)",
    "rain_mm": "Total rainfall (mm)",
}

st.set_page_config(page_title="Smog in Warsaw")


@st.cache_data  # Read and clean the data once.
def get_data():
    observations = pd.read_csv(
        ROOT / "data" / "warsaw_pm10_weather_2021_2025.csv", parse_dates=["date"], index_col="date"
    ).sort_index()
    data = load_data()
    observations[PM10] = data.set_index("date")[PM10]
    return data, observations


@st.cache_resource  # Train the models once.
def train_model(data):
    X_train, X_test, y_train, y_test = models.split_data(data)
    baseline, logistic = models.train_models(X_train, y_train)
    calibrator = models.fit_calibrator(data)
    return baseline, logistic, calibrator, X_train, X_test, y_test


def show_chart(chart):
    st.altair_chart(chart.properties(height=320), width="stretch")


def threshold_line():
    return (
        alt.Chart(pd.DataFrame({"threshold": [PM10_LIMIT]}))
        .mark_rule(color="#d06a42", strokeDash=[6, 4])
        .encode(y="threshold:Q")
    )


def comparison_row(name, result, smog_days):
    alerts = result["smog_days_caught"] + result["false_alarms"]
    return {
        "Model": name,
        "Precision": f"{result['precision']:.1%}" if alerts else "—",
        "Recall": f"{result['recall']:.1%}",
        "Smog days caught": f"{int(result['smog_days_caught'])} / {smog_days}",
        "False alarms": int(result["false_alarms"]),
    }


def set_forecast_weather(weather, observed_day=None):
    for field, value in weather.items():
        st.session_state[field] = float(value)
    st.session_state["forecast_observed_day"] = observed_day


def clear_forecast_day():
    st.session_state.pop("forecast_observed_day", None)


data, observations = get_data()
st.title("Smog in Warsaw", anchor="top")
st.markdown("Daily PM10 and weather at al. Niepodległości, 2021–2025.")
st.caption("Yevhenii, Filip and Wiktor")
st.image(
    ROOT / "assets" / "warsaw-smog.jpg",
    caption=(
        "Warsaw under smog, November 2015. "
        "[Photo by Radek Kołakowski](https://commons.wikimedia.org/wiki/File:Warszawski_smog_(22798350941).jpg) "
        "([CC BY 2.0](https://creativecommons.org/licenses/by/2.0/))."
    ),
    alt="Buildings in Warsaw’s Wola district fading into smog",
    width="stretch",
)

# 1. The question (1 minute)
st.header("Our question", anchor="our-question")
st.markdown(
    "**When is daily PM10 highest at our station, and how well can weather predict a smog day?**\n\n"
    "[PM10](https://www.eea.europa.eu/en/analysis/publications/air-quality-status-report-2025/particulate-matter) "
    "means tiny particles in the air. We measure how much of that material is in each cubic metre of air. "
    f"In this project, a day counts as a smog day when its daily average is above **{PM10_LIMIT} µg/m³**."
)
st.markdown(
    "A warning could help people plan outdoor activities on days with high PM10. "
    "We expected higher PM10 during the heating season, especially on cold days with weak wind. "
    "We also expected a weather model to catch more smog days than always predicting no smog."
)
st.markdown(
    "Look up a day under **Over time** in the [data charts](#evidence), or [try the forecast](#forecast)."
)

# 2. The data (2 minutes)
st.header("Our data", anchor="our-data")
st.markdown(
    "GIOŚ measured hourly PM10 at the roadside station MzWarAlNiepo. We got daily temperature, "
    "wind and rainfall from the nearby ERA5 grid cell through Open-Meteo. We matched the dates "
    "from both sources using UTC+1 throughout the year."
)
total, usable, missing = st.columns(3)
total.metric("Calendar days", f"{len(observations):,}")
usable.metric("Days analysed", f"{len(data):,}")
missing.metric("Days missing PM10", int(observations[PM10].isna().sum()))

with st.expander("From the original Excel file to the daily CSV"):
    raw_tab, clean_tab = st.tabs(["Original Excel", "Joined daily data"])
    with raw_tab:
        st.markdown(
            "Rows 1–6 describe the measurements. Column CG of the 2025 workbook contains "
            "the station series. This excerpt shows columns A and CG. "
            "[Download the 2025 GIOŚ archive](https://powietrze.gios.gov.pl/pjp/archives/downloadFile/644)."
        )
        st.table(pd.DataFrame(
            [
                ("Nr", "84"),
                ("Kod stacji", "MzWarAlNiepo"),
                ("Wskaźnik", "PM10"),
                ("Czas uśredniania", "1g"),
                ("Jednostka", "ug/m3"),
                ("Kod stanowiska", "MzWarAlNiepo-PM10-1g"),
                ("2025-01-01 01:00:00", "82.3"),
                ("2025-01-01 02:00:00", "40.2"),
                ("2025-01-01 03:00:00.005", "25.5"),
            ],
            columns=["A", "CG"],
        ))
    with clean_tab:
        visible = data[["date", PM10, *models.FEATURES]].head(5).copy()
        visible["date"] = visible["date"].dt.strftime("%Y-%m-%d")
        st.dataframe(
            visible.rename(columns={"date": "Date", PM10: UNIT, **LABELS}),
            hide_index=True,
        )
    st.markdown(
        "We rounded the slightly offset 2025 timestamps to their hour. A midnight reading "
        "belongs to the day just ended. We averaged days with at least 18 hourly readings "
        "and left the PM10 mean blank for the remaining days. The analysis excludes those "
        "blank PM10 records."
    )
st.caption(
    "Źródło danych: GIOŚ - EKOINFONET. "
    "[Station](https://powietrze.gios.gov.pl/pjp/current/station_details/info/530) · "
    "[Measurement archive](https://powietrze.gios.gov.pl/pjp/archives) · "
    "[Open-Meteo ERA5 weather CSV](https://archive-api.open-meteo.com/v1/archive?"
    "latitude=52.219298&longitude=21.004724&start_date=2021-01-01&end_date=2025-12-31&"
    "daily=temperature_2m_mean,wind_speed_10m_mean,rain_sum&models=era5&timezone=Etc%2FGMT-1&format=csv)"
)

# 3. What the data shows (2 minutes)
st.header("What the data shows", anchor="evidence")
time_tab, month_tab, temperature_tab, wind_tab = st.tabs(
    ["Over time", "By month", "Temperature", "Wind"]
)
with time_tab:
    st.subheader("Daily PM10")
    year_control, date_control = st.columns(2)
    year = year_control.selectbox("Show year", ["All years", *observations.index.year.unique()])
    period = observations if year == "All years" else observations.loc[str(year)]
    peak_day = period[PM10].idxmax().date()
    day = date_control.date_input(
        "Look up a date",
        value=peak_day,
        min_value=period.index.min().date(),
        max_value=period.index.max().date(),
        key=f"observed_day_{year}",
        help="Starts on the day with the highest reading in the selected period.",
    ) or peak_day
    count_above = int(period[PM10].gt(PM10_LIMIT).sum())
    count_measured = int(period[PM10].count())
    st.markdown(f"**{count_above:,} of {count_measured:,} measured days** were above {PM10_LIMIT} µg/m³.")

    daily = period[[PM10]].reset_index()
    trend = alt.Chart(daily).mark_line(
        strokeWidth=1.5, invalid="break-paths-filter-domains"
    ).encode(
        x=alt.X("date:T", title="Date"),
        y=alt.Y(f"{PM10}:Q", title=UNIT),
        tooltip=[alt.Tooltip("date:T", title="Date", format="%d %b %Y"),
                 alt.Tooltip(f"{PM10}:Q", title=UNIT, format=".1f")],
    )
    observation = period.loc[[pd.Timestamp(day)]]
    marker = alt.Chart(observation[[PM10]].reset_index()).encode(x=alt.X("date:T", title="Date"))
    selected_day_line = marker.mark_rule(color="#94979e")
    selected_day_point = marker.mark_circle(size=75).encode(y=alt.Y(f"{PM10}:Q", title=UNIT))
    show_chart(trend + threshold_line() + selected_day_line + selected_day_point)
    st.caption(f"The dashed line marks {PM10_LIMIT} µg/m³. The vertical line marks your day. Gaps show missing readings.")

    reading = observation.iloc[0]
    with st.container(border=True):
        st.markdown(f"**{day.day} {calendar.month_name[day.month]} {day.year}**")
        if pd.isna(reading[PM10]):
            st.write("No daily PM10 reading. The station recorded fewer than 18 hours that day.")
        else:
            cutoff_status = "above" if reading[PM10] > PM10_LIMIT else "at or below"
            st.markdown(f"**{reading[PM10]:.2f} µg/m³** measured PM10, {cutoff_status} the study's cutoff.")
        st.caption(
            f"Temperature {reading['temperature_c']:.1f} °C · "
            f"Wind {reading['wind_kmh']:.1f} km/h · Rainfall {reading['rain_mm']:.1f} mm"
        )
        if st.button(
            "Use this weather in the forecast",
            on_click=set_forecast_weather,
            args=(reading[models.FEATURES].to_dict(), day),
        ):
            st.markdown("Weather copied. [See the forecast](#forecast).")
with month_tab:
    st.subheader("Mean daily PM10 by calendar month")
    monthly = data.groupby("month", as_index=False)[PM10].mean()
    monthly["Month"] = monthly["month"].map(dict(enumerate(calendar.month_abbr)))
    bars = alt.Chart(monthly).mark_bar().encode(
        x=alt.X("Month:N", sort=list(calendar.month_abbr)[1:]),
        y=alt.Y(f"{PM10}:Q", title=f"Mean {UNIT}"),
        tooltip=["Month", alt.Tooltip(f"{PM10}:Q", title=f"Mean {UNIT}", format=".1f")],
    )
    show_chart(bars)
    highest_month = monthly.loc[monthly[PM10].idxmax()]
    month_name = calendar.month_name[int(highest_month["month"])]
    st.caption(f"{month_name} had the highest average daily PM10 at {highest_month[PM10]:.1f} µg/m³.")
for tab, field in ((temperature_tab, "temperature_c"), (wind_tab, "wind_kmh")):
    with tab:
        st.subheader("PM10 and temperature" if field == "temperature_c" else "PM10 and wind speed")
        scatter = alt.Chart(data).mark_circle(size=28, opacity=.40).encode(
            x=alt.X(f"{field}:Q", title=LABELS[field]),
            y=alt.Y(f"{PM10}:Q", title=UNIT),
            tooltip=[alt.Tooltip("date:T", title="Date", format="%d %b %Y"),
                     alt.Tooltip(f"{field}:Q", title=LABELS[field], format=".1f"),
                     alt.Tooltip(f"{PM10}:Q", title=UNIT, format=".1f")],
        )
        show_chart(scatter + threshold_line())

with st.expander("Descriptive statistics"):
    measures = {PM10: UNIT, **LABELS}
    summary = data[list(measures)].rename(columns=measures).agg(["mean", "median", "std"]).T
    st.table(summary.rename(columns={"mean": "Mean", "median": "Median", "std": "Std. dev."}).round(2))

st.subheader("Statistical tests")
st.caption("A small p-value means the result would be unusual if the test's starting assumption were true.")
test_results = json.loads((RESULTS / "statistical_tests.json").read_text(encoding="utf-8"))
season_means = data.groupby("heating_season")[PM10].mean()
wind_correlation = data[PM10].corr(data["wind_kmh"])
findings = {
    "Welch t-test": (
        f"Daily PM10 averaged {season_means[True]:.1f} µg/m³ in October to March "
        f"and {season_means[False]:.1f} µg/m³ in April to September."
    ),
    "One-way ANOVA": "Average PM10 varied by weekday. This test compares all seven days together.",
    "Pearson correlation test": f"Windier days tended to have lower PM10 (r = {wind_correlation:.2f}).",
}
for result in test_results:
    with st.container(border=True):
        st.markdown(f"**{result['test']}**")
        st.caption(f"Starting assumption (H₀). {result['null_hypothesis']}")
        st.markdown(f"**p = {result['p_value']:.3g}**")
        st.write(findings[result["test"]])
st.caption(
    "The tests treat days as independent. PM10 on nearby days often moves together, "
    "so the p-values need care."
)

# 4. The model (2 minutes)
st.header("Our model", anchor="our-model")
baseline, logistic, calibrator, X_train, X_test, y_test = train_model(data)
smog_days = int(y_test.sum())
st.markdown(
    f"We trained on {len(X_train):,} days from 2021 to 2024 and tested on {len(X_test):,} days in 2025. "
    "We chose logistic regression because the outcome is yes or no. It uses temperature, wind and rainfall. "
    "We gave extra weight to smog days because they were less common and easy to miss."
)
alert_threshold = st.session_state.get("alert_threshold", DEFAULT_ALERT_THRESHOLD)
threshold = alert_threshold / 100
baseline_result = models.evaluate(baseline, X_test, y_test, threshold)
logistic_result = models.evaluate(logistic, X_test, y_test, threshold)
metrics = [
    comparison_row("Always predicts no smog", baseline_result, smog_days),
    comparison_row("Logistic regression", logistic_result, smog_days),
]
st.caption(f"Test results at the current [alert threshold](#forecast) of {alert_threshold} points.")
st.dataframe(pd.DataFrame(metrics), hide_index=True)
st.caption(
    "Precision is the share of alerts that were correct. Recall is the share of smog days detected. "
    "A dash means the model issued zero alerts."
)
st.markdown(
    "The baseline always predicts the more common class. We focus on recall because a missed day "
    "is a missed chance to warn people. A lower threshold can catch more smog days and raise more false alarms."
)

keras_results = json.loads((RESULTS / "keras_results.json").read_text(encoding="utf-8"))
st.subheader("Keras comparison")
st.caption(
    f"Both models used the same 2025 test days at a fixed alert threshold of "
    f"{keras_results['threshold'] * 100:.0f} points."
)
comparison = [
    comparison_row(name, keras_results[key], keras_results["test_smog_days"])
    for name, key in (("Logistic regression", "logistic_regression"), ("Keras", "keras"))
]
st.dataframe(pd.DataFrame(comparison), hide_index=True)
keras_test = keras_results["keras"]
logistic_test = keras_results["logistic_regression"]
keras_caught = int(keras_test["smog_days_caught"])
logistic_caught = int(logistic_test["smog_days_caught"])
st.markdown(
    f"Keras caught {keras_caught} of {smog_days} smog days and raised "
    f"{int(keras_test['false_alarms'])} false alarms. Logistic regression caught {logistic_caught} "
    f"of {smog_days} and raised {int(logistic_test['false_alarms'])} false alarms. "
    "Both models used the same three weather variables."
)
if logistic_caught == keras_caught:
    st.write("Both models had the same recall at this cutoff.")
else:
    higher_recall = "Logistic regression" if logistic_caught > keras_caught else "Keras"
    st.write(f"{higher_recall} had higher recall at this cutoff. The forecast demo uses logistic regression.")
with st.expander("Keras learning curve"):
    st.image(RESULTS / "keras_learning_curve.png", caption="Training loss (dots) and validation loss (line)")
    st.caption(
        f"Trained for {keras_results['epochs']} epochs. The validation days came from the end of the "
        "training period so we could track how the network handled later dates."
    )
    st.write("Compare the line and dots to see whether training progress carries over to the validation days.")

# 5. Try it yourself (1.5 minutes)
st.header("Try the forecast", anchor="forecast")
st.markdown("Try an example temperature and wind speed, or enter your own forecast below.")
typical_weather = X_train.median().round(1)
example_weather = X_train[["temperature_c", "wind_kmh"]].quantile([0.25, 0.75]).round(1)
for button_column, label, quartile in zip(
    st.columns(2), ("Cold and calm", "Warm and windy"), (0.25, 0.75)
):
    weather = example_weather.loc[quartile].to_dict()
    button_column.button(label, on_click=set_forecast_weather, args=(weather,), width="stretch")

inputs, result_panel = st.columns([1.25, 1], gap="medium")
values = {}
with inputs:
    for field in models.FEATURES:
        st.session_state.setdefault(field, float(typical_weather[field]))
        values[field] = st.slider(
            LABELS[field], float(observations[field].min()), float(observations[field].max()),
            step=0.1, format="%.1f", key=field, on_change=clear_forecast_day,
        )

forecast = pd.DataFrame([values], columns=models.FEATURES)
margin = logistic.decision_function(forecast).reshape(-1, 1)
probability = calibrator.predict_proba(margin)[0, 1]
score = logistic.predict_proba(forecast)[0, 1]
score_points = score * 100
display_score = f"{score_points:.2f}"
if round(score_points, 2) == alert_threshold and score < threshold:
    display_score = f"<{alert_threshold}"
with result_panel:
    st.metric(
        "Estimated chance of a smog day",
        f"{probability:.1%}",
        help="We calibrated this estimate using dated examples from the training years.",
    )
    if score >= threshold:
        st.warning("The model would issue a smog alert.")
    else:
        st.info("The model would issue no alert at this setting.")
    st.caption(f"The alert score is {display_score} out of 100. Alerts start at {alert_threshold} points.")
    forecast_day = st.session_state.get("forecast_observed_day")
    if forecast_day is not None:
        actual_pm10 = observations.loc[pd.Timestamp(forecast_day), PM10]
        actual_reading = (
            f"The station measured {actual_pm10:.2f} µg/m³." if pd.notna(actual_pm10)
            else "The station has no daily PM10 reading for this date."
        )
        st.caption(f"Weather from {forecast_day:%d %b %Y}. {actual_reading}")

with st.expander("Adjust when an alert appears"):
    st.write(
        "The alert score gives extra weight to smog days. Moving the cutoff changes the alert decision "
        "and leaves the estimated chance for the same weather unchanged."
    )
    st.slider(
        "Minimum score for an alert", 5, 95, DEFAULT_ALERT_THRESHOLD, step=5, key="alert_threshold",
        help="A lower threshold can catch more smog days and trigger more false alarms.",
    )
    st.markdown(
        f"In the 2025 test, this setting caught **{logistic_result['smog_days_caught']} of {smog_days} smog days** "
        f"and issued **{logistic_result['false_alarms']} false alarms**."
    )
    st.caption(
        "A false alarm is a day when the model issued an alert "
        f"and the daily PM10 average was {PM10_LIMIT} µg/m³ or lower."
    )

# 6. Is our result real? (1.5 minutes)
st.header("Is our result real?", anchor="limitations")
st.markdown(
    "We studied one station beside a major road, with weather from an ERA5 grid cell. "
    "Our test used one year of historical weather. Forecast errors, traffic and other emissions "
    "can affect how well the alerts work in practice."
)
st.subheader("What surprised us")
st.write(
    "Our baseline was right on 90% of the test days and missed all 36 smog days. "
    "It got most days right by always predicting no smog. That made recall more useful to us than accuracy."
)
st.subheader("What AI got wrong")
st.write(
    "We used AI to write the score display. With the cutoff set to 35, the page showed 35.00 for 1 April 2023 "
    "even though it gave no alert. We reproduced it using that day’s weather and found that the unrounded score "
    "was just below 35. The page now shows ‘<35’ in that case."
)
st.markdown(
    "With more time, we would test the model on a second Warsaw station and use weather forecasts "
    "available the day before each reading."
)
