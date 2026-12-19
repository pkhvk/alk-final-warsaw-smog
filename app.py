"""Smog in Warsaw. Run locally with streamlit run app.py."""

import base64
import calendar
import inspect
import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

import models
from tools import load_data
from smog_tests import run_tests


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

st.set_page_config(page_title="Smog in Warsaw", layout="wide")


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


def mean_bars(labels, means):
    table = pd.DataFrame({"Period": labels, "Mean": means})
    bars = alt.Chart(table).encode(
        x=alt.X("Period:N", sort=labels, title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("Mean:Q", title="Mean " + UNIT, scale=alt.Scale(zero=True, domainMin=0, domainMax=50)),
    )
    return bars.mark_bar(color="#187594", cornerRadiusTopLeft=3, cornerRadiusTopRight=3) + bars.mark_text(
        dy=-9, color="#132f3b", fontSize=12
    ).encode(text=alt.Text("Mean:Q", format=".1f"))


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


def select_calendar_day():
    selected = st.session_state["air_calendar"]["selection"]["pick_day"]
    if selected:
        date = pd.Timestamp(selected[0]["date_label"])
        st.session_state["chart_view"] = "Over time"
        st.session_state["chart_year"] = date.year
        st.session_state[f"observed_day_{date.year}"] = date.date()
        st.session_state["calendar_date"] = date


def show_calendar(observations):
    st.subheader("Five years of air in Warsaw")
    st.caption("Select a day to see it on the PM10 chart.")
    years = ["All years", *observations.index.year.unique()]
    year = st.pills("Calendar year", years, default="All years", label_visibility="collapsed") or "All years"
    days = observations.copy() if year == "All years" else observations.loc[str(year)].copy()
    smog_count = int(days[PM10].gt(PM10_LIMIT).sum())
    missing_count = int(days[PM10].isna().sum())
    st.markdown(f"**{smog_count} smog days** out of {days[PM10].count():,} measured days · {missing_count} missing")
    days["date_label"] = days.index.strftime("%Y-%m-%d")
    days["month_label"] = days.index.strftime("%b %Y")
    days["day"] = days.index.day
    days["reading"] = days[PM10].map(lambda x: f"{x:.2f} µg/m³" if pd.notna(x) else "Missing")
    bands = ["Up to 25", "Over 25 to 50", "Over 50 to 100", "Over 100", "Missing"]
    days["band"] = pd.cut(days[PM10], [-1, 25, PM10_LIMIT, 100, float("inf")], labels=bands[:-1])
    days["band"] = days["band"].astype(object).fillna("Missing")
    colors = ["#c6e3ed", "#62a5bf", "#fa9959", "#bd4317", "#182936"]
    pick = alt.selection_point(name="pick_day", fields=["date_label"], toggle=False, clear=False)
    chart = alt.Chart(days.reset_index(drop=True)).mark_rect(
        cornerRadius=2, strokeWidth=1.2, cursor="pointer"
    ).encode(
        x=alt.X("day:O", title="Day of month", axis=alt.Axis(orient="top", labelAngle=0, labelOverlap=True)),
        y=alt.Y("month_label:O", sort=list(days["month_label"].unique()), title=None),
        color=alt.Color("band:N", scale=alt.Scale(domain=bands, range=colors),
                        legend=alt.Legend(orient="bottom", title=UNIT, columns=2)),
        stroke=alt.condition(pick, alt.value("#071b27"), alt.value("#f8fafb"), empty=False),
        tooltip=[alt.Tooltip("date_label:N", title="Date"), alt.Tooltip("reading:N", title="PM10"),
                 alt.Tooltip("pm10_hours:Q", title="Hourly readings")],
    ).add_params(pick).properties(height=660 if year == "All years" else 300)
    st.altair_chart(chart, width="stretch", key="air_calendar", on_select=select_calendar_day)
    date = st.session_state.get("calendar_date")
    if date in days.index:
        reading = days.loc[date]
        text = (f"**{date:%d %B %Y}** · PM10 **{reading['reading']}** · "
                f"{int(reading['pm10_hours'])} hourly readings")
        chart_date = st.session_state.get(f"observed_day_{date.year}")
        if st.session_state.get("chart_year") == date.year and chart_date == date.date():
            text += " · [Explore this day](#evidence)"
        st.markdown(text)


data, observations = get_data()
assets = ROOT / "assets"
st.html(assets / "style.css")
frames = []
for path in sorted((assets / "skyline").glob("*.webp")):
    image = base64.b64encode(path.read_bytes()).decode()
    frames.append(f'<img src="data:image/webp;base64,{image}" alt="">')
cover = (assets / "cover.html").read_text(encoding="utf-8")
st.html(cover.replace("LIMIT", str(PM10_LIMIT)).replace("FRAMES", "".join(frames)), unsafe_allow_javascript=True)
st.caption("Yevhenii, Filip and Wiktor · Warsaw, al. Niepodległości · 2021–2025")

# 1. The question (1 minute)
st.header("Our question", anchor="our-question")
st.markdown(
    "**When is daily PM10 highest at our station, and how well can weather predict a smog day?**\n\n"
    "[PM10](https://www.eea.europa.eu/en/analysis/publications/air-quality-status-report-2025/particulate-matter) "
    "means tiny particles in the air. We measure how much of that material is in each cubic metre of air. "
    f"In this project, a day counts as a smog day when its daily average is above **{PM10_LIMIT} µg/m³**."
)
st.markdown(
    "Would you go for a run tomorrow morning? A warning could help you decide when to go. "
    "We expected higher PM10 from October to March, especially on cold days with weak wind. "
    "We also expected a weather model to catch more smog days than always predicting no smog."
)
st.markdown(
    "Look up a day under **Over time** in the [data charts](#evidence), or [try the forecast](#forecast)."
)

# 2. The data (2 minutes)
st.header("Our data", anchor="our-data")
st.markdown(
    "GIOŚ measured hourly PM10 at the roadside station on al. Niepodległości (MzWarAlNiepo). We got daily temperature, "
    "wind and rainfall from the nearby ERA5 grid cell through Open-Meteo. We matched the dates "
    "from both sources using UTC+1 throughout the year."
)
total, usable, missing = st.columns(3)
total.metric("Calendar days", f"{len(observations):,}")
usable.metric("Days analysed", f"{len(data):,}")
missing.metric("Days missing PM10", int(observations[PM10].isna().sum()))

st.markdown(
    "We needed at least 18 hourly readings to calculate a daily mean. On days with fewer readings, "
    "we left PM10 blank. A zero would have made the air look cleaner."
)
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
        "In 2025, timestamps drifted up to 43.79 seconds past the hour. We rounded them to the nearest hour. "
        "We counted midnight as the last reading of the previous day and excluded days without a PM10 mean."
    )
st.caption(
    "Źródło danych: GIOŚ - EKOINFONET. "
    "[Station](https://powietrze.gios.gov.pl/pjp/current/station_details/info/530) · "
    "[Measurement archive](https://powietrze.gios.gov.pl/pjp/archives) · "
    "[Open-Meteo ERA5 weather CSV](https://archive-api.open-meteo.com/v1/archive?"
    "latitude=52.219298&longitude=21.004724&start_date=2021-01-01&end_date=2025-12-31&"
    "daily=temperature_2m_mean,wind_speed_10m_mean,rain_sum&models=era5&timezone=Etc%2FGMT-1&format=csv)"
)

show_calendar(observations)

# 3. What the data shows (2 minutes)
st.header("What the data shows", anchor="evidence")
time_tab, month_tab, temperature_tab, wind_tab = st.tabs(
    ["Over time", "By month", "Temperature", "Wind"], key="chart_view", on_change="rerun"
)
with time_tab:
    st.subheader("Daily PM10")
    year_control, date_control = st.columns(2)
    year = year_control.selectbox("Show year", ["All years", *observations.index.year.unique()], key="chart_year")
    period = observations if year == "All years" else observations.loc[str(year)]
    peak_day = period[PM10].idxmax().date()
    day_key = f"observed_day_{year}"
    lowest_day = period[PM10].idxmin().date()
    missing_dates = period.index[period[PM10].isna()]
    examples = {"Highest PM10": peak_day, "Lowest PM10": lowest_day}
    if len(missing_dates):
        examples["Missing reading"] = missing_dates[0].date()
    with st.container(horizontal=True):
        for label, example in examples.items():
            if st.button(label):
                st.session_state[day_key] = example
    if st.session_state.get(day_key) is None:
        st.session_state[day_key] = peak_day
    day = date_control.date_input(
        "Look up a date",
        value=None,
        min_value=period.index.min().date(),
        max_value=period.index.max().date(),
        key=day_key,
        help="Starts on the day with the highest reading in the selected period.",
    )
    count_above = int(period[PM10].gt(PM10_LIMIT).sum())
    count_measured = int(period[PM10].count())
    st.markdown(f"**{count_above:,} of {count_measured:,} measured days** were above {PM10_LIMIT} µg/m³.")

    daily = period[[PM10]].reset_index()
    trend = alt.Chart(daily).mark_line(
        color="#187594", strokeWidth=1.5, invalid="break-paths-filter-domains"
    ).encode(
        x=alt.X("date:T", title="Date"),
        y=alt.Y(f"{PM10}:Q", title=UNIT),
        tooltip=[alt.Tooltip("date:T", title="Date", format="%d %b %Y"),
                 alt.Tooltip(f"{PM10}:Q", title=UNIT, format=".1f")],
    )
    observation = period.loc[[pd.Timestamp(day)]]
    marker = alt.Chart(observation[[PM10]].reset_index()).encode(x=alt.X("date:T", title="Date"))
    selected_day_line = marker.mark_rule(color="#94979e")
    selected_day_point = marker.mark_circle(size=145, color="#c44711", stroke="white", opacity=1).encode(y=alt.Y(f"{PM10}:Q", title=UNIT))
    show_chart(trend + threshold_line() + selected_day_line + selected_day_point)
    st.caption(f"The dashed line marks {PM10_LIMIT} µg/m³. The vertical line marks your day. Gaps show missing readings.")

    reading = observation.iloc[0]
    with st.container(key="day"):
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
    bars = alt.Chart(monthly).mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5).encode(
        color=alt.condition(alt.datum.pm10_ug_m3 == float(monthly[PM10].max()), alt.value("#c44711"), alt.value("#187594")),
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
        scatter = alt.Chart(data).mark_circle(size=32, opacity=.5).encode(
            color=alt.condition(alt.datum.pm10_ug_m3 > PM10_LIMIT, alt.value("#c44711"), alt.value("#187594")),
            x=alt.X(f"{field}:Q", title=LABELS[field]),
            y=alt.Y(f"{PM10}:Q", title=UNIT),
            tooltip=[alt.Tooltip("date:T", title="Date", format="%d %b %Y"),
                     alt.Tooltip(f"{field}:Q", title=LABELS[field], format=".1f"),
                     alt.Tooltip(f"{PM10}:Q", title=UNIT, format=".1f")],
        )
        show_chart(scatter + threshold_line())
        st.caption("Each dot represents one day. Orange dots are above our smog cutoff of 50 µg/m³.")

with st.expander("Descriptive statistics"):
    measures = {PM10: UNIT, **LABELS}
    summary = data[list(measures)].rename(columns=measures).agg(["mean", "median", "std"]).T
    st.table(summary.rename(columns={"mean": "Mean", "median": "Median", "std": "Std. dev."}).round(2))

st.subheader("Statistical tests")
st.caption("A small p-value means the result would be unusual if the starting assumption were true.")
test_results = json.loads((RESULTS / "statistical_tests.json").read_text(encoding="utf-8"))
tests = run_tests(data)
season_means = data.groupby("heating_season")[PM10].mean()
weekday_means = data.groupby("day_of_week")[PM10].mean().reindex(list(calendar.day_name))
wind_correlation = tests["Pearson correlation test"].statistic
findings = {
    "Welch t-test": (
        f"Mean PM10 was higher in the heating season. From October to March it averaged "
        f"{season_means[True]:.1f} µg/m³, compared with {season_means[False]:.1f} µg/m³ from April to September."
    ),
    "One-way ANOVA": "Mean PM10 varied by weekday. This test alone cannot tell us which pairs differed.",
    "Pearson correlation test": f"Windier days tended to have lower PM10 (r = {wind_correlation:.2f}). The orange line shows the linear trend.",
}
season_chart = mean_bars(["Oct–Mar", "Apr–Sep"], [season_means[True], season_means[False]])
weekday_chart = mean_bars(list(calendar.day_abbr), weekday_means.tolist())
wind_points = alt.Chart(data[["wind_kmh", PM10]]).encode(
    x=alt.X("wind_kmh:Q", title=LABELS["wind_kmh"]),
    y=alt.Y(f"{PM10}:Q", title=UNIT, scale=alt.Scale(domainMin=0)),
)
wind_trend = wind_points.transform_regression("wind_kmh", PM10).mark_line(color="#b13e0f", strokeWidth=3, clip=True)
charts = {
    "Welch t-test": season_chart,
    "One-way ANOVA": weekday_chart,
    "Pearson correlation test": wind_points.mark_circle(color="#187594", size=9, opacity=.22) + wind_trend,
}
for result in test_results:
    name = result["test"]
    explanation, visual = st.columns([1.2, 1], vertical_alignment="center")
    with explanation:
        st.markdown(f"**{name}** · p = {result['p_value']:.3g}")
        st.caption(f"H₀ · {result['null_hypothesis']}")
        st.write(findings[name])
    with visual:
        st.altair_chart(charts[name].properties(height=168), width="stretch")
st.caption(
    "The tests assume independent days. PM10 on nearby days often moves together, "
    "so the p-values need care. These links alone cannot tell us what caused the differences."
)
with st.expander("How we calculated the tests"):
    st.code("from scipy import stats\n\n" + inspect.getsource(run_tests), language="python")
    for result in test_results:
        name = result["test"]
        st.caption(f"{name} · calculated p = {tests[name].pvalue:.5g} · saved p = {result['p_value']:.5g}")

# 4. The model (2 minutes)
st.header("Our model", anchor="our-model")
baseline, logistic, calibrator, X_train, X_test, y_test = train_model(data)
smog_days = int(y_test.sum())
st.markdown(
    f"We trained on {len(X_train):,} days from 2021 to 2024 and tested on {len(X_test):,} days in 2025. "
    "Our baseline always predicts the most common outcome, a day without smog. "
    "Logistic regression uses temperature, wind and rainfall to predict a yes or no outcome. "
    "We gave extra weight to smog days because they were less common and easy to miss."
)
alert_threshold = st.session_state.get("alert_threshold", DEFAULT_ALERT_THRESHOLD)
threshold = alert_threshold / 100
baseline_result = models.evaluate(baseline, X_test, y_test, threshold)
logistic_result = models.evaluate(logistic, X_test, y_test, threshold)
keras_results = json.loads((RESULTS / "keras_results.json").read_text(encoding="utf-8"))
st.subheader(f"How many of the {smog_days} smog days did we catch?")
st.caption(f"One circle per smog day in 2025, grouped by outcome. All three models use the same {keras_results['threshold'] * 100:.0f}-point cutoff here.")
choices = {"Baseline": "baseline", "Logistic regression": "logistic_regression", "Keras": "keras"}
choice = st.radio("Compare models", choices.keys(), index=1, horizontal=True, label_visibility="collapsed")
result = keras_results[choices[choice]]
caught = int(result["smog_days_caught"])
missed = smog_days - caught
dots = "<i></i>" * caught + '<i class="miss"></i>' * missed
st.html(f"""
    <div class="tally">
      <div class="dots" aria-hidden="true">{dots}</div>
      <div><strong>{caught} caught</strong><br>
      <span>{missed} missed</span><br>
      {int(result["false_alarms"])} false alarms on other days</div>
    </div>
""")
if choice == "Baseline":
    st.write(f"Always saying ‘no smog’ gave us {result['accuracy']:.0%} accuracy. It never warned us.")

st.subheader("Keras comparison")
fixed_cutoff = round(keras_results["threshold"] * 100)
st.caption(f"All three models · {keras_results['test_days']} days in 2025 · fixed cutoff of {fixed_cutoff} points")
comparison = [
    comparison_row(name, keras_results[key], keras_results["test_smog_days"])
    for name, key in choices.items()
]
st.dataframe(pd.DataFrame(comparison), hide_index=True)
st.caption(
    "Precision is the share of alerts that were correct. Recall is the share of smog days detected. "
    "The baseline issued no alerts, so its precision is undefined."
)
keras_test = keras_results["keras"]
logistic_test = keras_results["logistic_regression"]
for metric in ("recall", "precision"):
    if logistic_test[metric] == keras_test[metric]:
        st.write(f"Both models had the same {metric}.")
    else:
        winner = "Logistic regression" if logistic_test[metric] > keras_test[metric] else "Keras"
        st.write(f"{winner} had higher {metric} at {fixed_cutoff} points.")
st.write(
    "We chose logistic regression for the forecast because we wanted to miss fewer smog days. "
    "A missed day leaves people without a warning. Too many false alarms can make people ignore alerts."
)
layers = [f"{len(models.FEATURES)} inputs"] + keras_results["network"].replace("relu", "ReLU").split(" -> ")
st.html('<div class="layers">' + '<span>→</span>'.join(f"<b>{layer}</b>" for layer in layers) + '</div>')
st.caption(
    "During training, dropout randomly switches off some outputs of the first hidden layer. "
    "The last layer gives one score between 0 and 1. We used binary cross-entropy for the two outcomes."
)
with st.expander("Keras learning curve"):
    st.image(RESULTS / "keras_learning_curve.png", caption="Training loss (dots) and validation loss (line)")
    fit_days = int(.8 * len(X_train))
    st.caption(
        f"We fitted Keras on the first {fit_days:,} days and used the last {len(X_train) - fit_days} "
        f"days of 2021–2024 for validation. We trained for {keras_results['epochs']} epochs."
    )
    st.write(
        "Validation loss reached its lowest point around epoch 6. Training loss kept falling, "
        "but validation loss edged up. That suggests some overfitting."
    )

# 5. Try it yourself (1.5 minutes)
st.header("Try it yourself", anchor="forecast")
st.subheader("Try the forecast")
st.write("Enter tomorrow’s forecast or try the same dry day with two wind speeds. Both examples use 5 °C and no rain.")
default_weather = {"temperature_c": 5.0, "wind_kmh": 5.0, "rain_mm": 0.0}
with st.container(horizontal=True):
    for label, wind in (("Light wind · 5 km/h", 5), ("Stronger wind · 20 km/h", 20)):
        weather = default_weather.copy()
        weather["wind_kmh"] = wind
        st.button(label, on_click=set_forecast_weather, args=(weather,))

inputs, result_panel = st.columns([1.25, 1], gap="medium")
values = {}
with inputs:
    for field in models.FEATURES:
        st.session_state.setdefault(field, default_weather[field])
        values[field] = st.slider(
            LABELS[field], float(observations[field].min()), float(observations[field].max()),
            step=0.1, format="%.1f", key=field, on_change=clear_forecast_day,
        )
    with st.expander("Adjust when an alert appears", expanded=True):
        st.slider(
            "Minimum score for an alert", 5, 95, DEFAULT_ALERT_THRESHOLD, step=5, key="alert_threshold",
            help="A lower threshold can catch more smog days and trigger more false alarms.",
        )

forecast = pd.DataFrame([values], columns=models.FEATURES)
margin = logistic.decision_function(forecast).reshape(-1, 1)
probability = calibrator.predict_proba(margin)[0, 1]
score = logistic.predict_proba(forecast)[0, 1]
score_points = score * 100
display_score = f"{score_points:.2f}"
if round(score_points, 2) == alert_threshold and score < threshold:
    display_score = f"<{alert_threshold}"
with result_panel.container(key="outlook"):
    st.metric(
        "Estimated chance of a smog day",
        f"{probability:.1%}",
    )
    if score >= threshold:
        st.warning("The model would issue a smog alert.")
    else:
        st.info("The model would issue no alert at this setting.")
    st.html(f"""
        <div class="score-labels">
          <span>Score {display_score.replace("<", "&lt;")} / 100</span>
          <span>Cutoff {alert_threshold}</span>
        </div>
        <div class="score-track" aria-hidden="true">
          <b style="width: {score_points}%"></b>
          <i style="left: {alert_threshold}%"></i>
        </div>
    """)
    st.caption("The blue bar shows the weighted score. An alert starts at the orange line.")
    forecast_day = st.session_state.get("forecast_observed_day")
    if forecast_day is not None:
        actual_pm10 = observations.loc[pd.Timestamp(forecast_day), PM10]
        actual_reading = (
            f"The station measured {actual_pm10:.2f} µg/m³." if pd.notna(actual_pm10)
            else "The station has no daily PM10 reading for this date."
        )
        st.caption(f"Historical ERA5 weather from {forecast_day:%d %b %Y}. {actual_reading}")
        if pd.notna(actual_pm10):
            matched = (actual_pm10 > PM10_LIMIT) == (score >= threshold)
            st.write("The alert decision matched the station reading." if matched else "The alert decision disagreed with the station reading.")

if st.toggle("Show how the weather turns into an alert", key="weather_steps"):
    decision = "Alert" if score >= threshold else "No alert"
    st.html(f"""
        <div class="flow">
          <div>{values['temperature_c']:.1f} °C &nbsp; · &nbsp; {values['wind_kmh']:.1f} km/h &nbsp; · &nbsp; {values['rain_mm']:.1f} mm</div>
          <div class="fit">↓ &nbsp; Logistic regression</div>
          <div class="branches">
            <div>Estimated chance<strong>{probability:.1%}</strong>After calibration</div>
            <div>Weighted score<strong>{display_score.replace("<", "&lt;")} / 100</strong>{decision} at {alert_threshold} points</div>
          </div>
        </div>
    """)
    st.write(
        "We scaled temperature, wind and rainfall and fitted a weight for each. "
        "Wind has a negative weight, so stronger wind lowers the score when the other inputs stay fixed."
    )
    st.write(
        "We gave rare smog days extra weight in training. For the percentage, we checked predictions "
        "against five successive blocks of days in 2021–2024. Each prediction used only earlier days. "
        "A second logistic regression used these results to estimate how often smog occurred."
    )

st.subheader("What would this cutoff have meant in 2025?")
hits, false = st.columns(2)
hits.metric("Smog days caught", f"{logistic_result['smog_days_caught']} / {smog_days}")
false.metric("False alarms", logistic_result["false_alarms"])
if alert_threshold == fixed_cutoff:
    st.markdown(f"At {fixed_cutoff} points, we missed **{smog_days - int(logistic_result['smog_days_caught'])} of {smog_days}** smog days.")
else:
    extra_days = logistic_result["smog_days_caught"] - int(logistic_test["smog_days_caught"])
    extra_false = logistic_result["false_alarms"] - int(logistic_test["false_alarms"])
    st.markdown(f"Compared with {fixed_cutoff} points · **{extra_days:+d}** smog days caught · **{extra_false:+d}** false alarms")
st.caption(
    f"A false alarm means we issued an alert on a day with PM10 at or below {PM10_LIMIT} µg/m³. "
    "Changing the cutoff changes which scores trigger alerts. The estimated chance stays the same."
)
if st.toggle("Show precision and recall at this cutoff", key="live_metrics"):
    st.caption(f"2025 test results at {alert_threshold} points")
    metrics = [
        comparison_row("Baseline", baseline_result, smog_days),
        comparison_row("Logistic regression", logistic_result, smog_days),
    ]
    st.dataframe(pd.DataFrame(metrics), hide_index=True)

# 6. Is our result real? (1.5 minutes)
st.header("Is our result real?", anchor="limitations")
st.markdown(
    "We studied one station beside a major road, with weather from an ERA5 grid cell. "
    "Our test used one year of historical weather. Forecast errors, traffic and other emissions "
    "can affect how well the alerts work in practice."
)
st.subheader("What surprised us")
baseline_test = keras_results["baseline"]
st.html(f"""
    <div class="closing">
      <div>Baseline<strong>{baseline_test['accuracy']:.0%} accuracy</strong>
      {int(baseline_test['smog_days_caught'])} of {smog_days} smog days caught</div>
      <div>Logistic regression at {fixed_cutoff} points<strong>{logistic_test['accuracy']:.0%} accuracy</strong>
      {int(logistic_test['smog_days_caught'])} of {smog_days} smog days caught · {int(logistic_test['false_alarms'])} false alarms</div>
    </div>
""")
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

st.markdown("[Back to the skyline](#top)")
