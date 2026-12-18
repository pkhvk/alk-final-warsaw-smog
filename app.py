"""app.py - Smog in Warsaw, final project website.

Run it on your computer with:   streamlit run app.py
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from scipy import stats
import models                           # the split, baseline and logistic regression (Wiktor)
from tools import load_data

st.set_page_config(page_title="Smog in Warsaw", page_icon="🌫️")

ROOT = Path(__file__).resolve().parent


@st.cache_data                          # read and clean the data ONCE, not on every click
def get_data():
    return load_data()


@st.cache_resource                      # train the model ONCE
def train_model(data):
    X_train, X_test, y_train, y_test = models.split_data(data)     # learn from 2021-2024, test on 2025
    baseline, model = models.train_models(X_train, y_train)        # "never smog" and logistic regression
    return model, baseline, X_test, y_test


data = get_data()
FEATURES = models.FEATURES              # temperature, wind, rain - the same as in keras_part.ipynb
TARGET = models.TARGET
LABELS = {
    "pm10_ug_m3": "PM10 (µg/m³)",
    "temperature_c": "Temperature (°C)",
    "wind_kmh": "Wind speed (km/h)",
    "rain_mm": "Rain (mm)",
}

st.title("Can the weather predict smog in Warsaw?")
st.caption("Final project · Introduction to Python and ML · Team: Yevhenii, Filip, Wiktor")

# ---------------------------------------------------------------- 1. the question (1 min)
st.header("1️⃣ Our question")
st.markdown("""
**Question:** When is daily PM10 highest at one monitoring station in Warsaw, and how well can
temperature, wind and rain predict a day when PM10 exceeds 50 µg/m³?

**What we expected (our hypothesis, written in the README on 16 December 2026):** higher PM10 during the heating
season (October to March), especially on colder days with weaker wind. We also expected a model using
weather to catch more high-PM10 days than a baseline that predicts the most common class.
""")

# ---------------------------------------------------------------- 2. the data (2 min)
st.header("2️⃣ Our data")
st.markdown("""
- **PM10:** hourly measurements from the GIOŚ station on al. Niepodległości (MzWarAlNiepo), 2021–2025
- **Weather:** daily mean temperature, mean wind speed and total rain (ERA5, via Open-Meteo), joined by date
- **Cleaning:** we averaged PM10 per day and dropped the 13 days with fewer than 18 hourly readings
- **Label:** a day is a *smog day* if its average PM10 is strictly above 50 µg/m³
""")
st.write(f"{len(data)} rows, {data.shape[1]} columns")
st.dataframe(data.head(10))

# ---------------------------------------------------------------- 3. what the data shows (2 min)
st.header("3️⃣ What the data shows")
st.subheader("Descriptive statistics")
described = data[list(LABELS)].describe().rename(columns=LABELS)
described = described.rename(index={"50%": "median"}).round(2)
st.dataframe(described)

fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(data["date"], data["pm10_ug_m3"], linewidth=0.8)
ax.axhline(50, color="red", linestyle="--", label="50 µg/m³")
ax.set_xlabel("Date")
ax.set_ylabel(LABELS["pm10_ug_m3"])
ax.set_title("Daily PM10 over time")
ax.legend()
st.pyplot(fig)

monthly = data.groupby("month")["pm10_ug_m3"].mean()
fig, ax = plt.subplots(figsize=(9, 4))
ax.bar(monthly.index, monthly)
ax.set_xticks(range(1, 13))
ax.set_xlabel("Month")
ax.set_ylabel("Average PM10 (µg/m³)")
ax.set_title("Average PM10 by month")
st.pyplot(fig)

column = st.selectbox("Choose a weather variable", FEATURES, format_func=LABELS.get)
fig, ax = plt.subplots(figsize=(9, 4))
ax.scatter(data[column], data["pm10_ug_m3"], alpha=0.4)
ax.axhline(50, color="red", linestyle="--", label="50 µg/m³")
ax.set_xlabel(LABELS[column])
ax.set_ylabel(LABELS["pm10_ug_m3"])
ax.set_title(f"Daily PM10 vs {LABELS[column]}")
ax.legend()
st.pyplot(fig)


def p_text(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


st.subheader("Statistical tests")
heating = data.loc[data["heating_season"], "pm10_ug_m3"]
other = data.loc[~data["heating_season"], "pm10_ug_m3"]
t = stats.ttest_ind(heating, other, equal_var=False)
verdict = "we reject H₀" if t.pvalue < 0.05 else "we cannot reject H₀"
st.markdown(f"""
**t-test (Welch).** H₀: mean PM10 is the same in October–March and April–September.
Means: **{heating.mean():.1f}** vs **{other.mean():.1f}** µg/m³, {p_text(t.pvalue)}, so {verdict}.
""")

days = [g["pm10_ug_m3"] for _, g in data.groupby("day_of_week")]
a = stats.f_oneway(*days)
verdict = "we reject H₀" if a.pvalue < 0.05 else "we cannot reject H₀"
st.markdown(f"""
**ANOVA.** H₀: mean PM10 is the same on every day of the week.
F = {a.statistic:.2f}, {p_text(a.pvalue)}, so {verdict}.
""")

c = stats.pearsonr(data["wind_kmh"], data["pm10_ug_m3"])
st.markdown(f"""
**Correlation.** Wind speed and PM10: r = **{c.statistic:.2f}**, {p_text(c.pvalue)}.
A negative r means windier days tend to have less PM10.
""")

# ---------------------------------------------------------------- 4. our model (2 min)
st.header("4️⃣ Our model")
model, baseline, X_test, y_test = train_model(data)
threshold = st.slider("Alert threshold: we raise a smog alert when the model's score is at least ...",
                      0.05, 0.95, models.THRESHOLD, 0.05)
rows = {}
for name, m in [("Logistic regression", model), ("Baseline: never smog", baseline)]:
    s = models.evaluate(m, X_test, y_test, threshold)
    alerts = s["smog_days_caught"] + s["false_alarms"]
    rows[name] = {
        "Recall": f"{s['recall']:.0%}",
        "Precision": f"{s['precision']:.0%}" if alerts else "n/a (no alerts)",
        "Smog days caught": f"{s['smog_days_caught']} of {int(y_test.sum())}",
        "False alarms": s["false_alarms"],
    }
st.table(pd.DataFrame(rows).T.astype(str))
st.caption("A lower threshold means more alerts: more smog days caught (recall up) but more false alarms "
           "(precision down). For people with asthma a missed smog day is worse than a false alarm.")
st.markdown("""
We trained on 2021–2024 and tested on 2025. We use logistic regression because the answer is yes or no.
Smog days are rare, so we weight them more heavily (`class_weight="balanced"`), and we don't use accuracy:
a model that always says "no smog" would look accurate and be useless.
**Recall** is the share of real smog days we catch. **Precision** is the share of our alerts that were right.
""")

st.subheader("Our Keras network (part I)")
results_file = ROOT / "results" / "keras_results.json"           # made by keras_part.ipynb on our computer
if results_file.exists():
    keras_results = json.loads(results_file.read_text())
    compare = pd.DataFrame({
        name: {
            "Recall": f"{keras_results[key]['recall']:.0%}",
            "Precision": f"{keras_results[key]['precision']:.0%}",
            "Smog days caught": f"{keras_results[key]['smog_days_caught']:.0f} of {keras_results['test_smog_days']}",
            "False alarms": f"{keras_results[key]['false_alarms']:.0f}",
        }
        for name, key in [("Keras network", "keras"), ("Logistic regression", "logistic_regression")]
    }).T
    st.table(compare)
    st.caption(f"Network: {keras_results['network']} · {keras_results['epochs']} epochs · "
               f"threshold {keras_results['threshold']} · test year 2025 · trained in keras_part.ipynb, not on this website")
    st.image(str(ROOT / "results" / "keras_learning_curve.png"))
    st.markdown("""
The network did **not** beat the logistic regression: with only three weather inputs it catches about the same
smog days and makes about the same number of false alarms. A more flexible model cannot find a pattern that
three numbers do not contain. The validation loss stays flat while the training loss goes down, so more epochs
would not help - the network starts to learn the training years by heart rather than general rules.
""")
else:
    st.warning("No Keras results yet: run keras_part.ipynb - it saves results/keras_results.json and the learning curve.")

# ---------------------------------------------------------------- 5. try it yourself (1.5 min)
st.header("5️⃣ Try it yourself")
st.write("Set tomorrow's weather:")
values = {}
for feature in FEATURES:                                         # one slider per input column
    values[feature] = st.slider(LABELS[feature], float(data[feature].min()), float(data[feature].max()),
                                float(data[feature].median()))
new_row = pd.DataFrame([values])[FEATURES]                       # one row with the visitor's values
st.metric("Smog risk score", f"{model.predict_proba(new_row)[0, 1]:.0%}")
st.caption("Above 50% the model raises a smog alert. Because smog days are weighted more heavily, "
           "this is a risk score and is higher than the real-world probability.")

# ---------------------------------------------------------------- 6. is our result real? (1.5 min)
st.header("6️⃣ Is our result real?")
st.markdown("""
- **Limitations of our data:** one station, next to a major road, so it doesn't describe all of Warsaw.
  The weather is ERA5 reanalysis for a grid cell, not measured at the station.
- **Limitations of our model:** only three weather inputs, no information on emissions or yesterday's PM10,
  and only one test year. It was trained on observed weather, so with a real forecast it would likely do worse.
- **What surprised us:** TODO
- **What the AI got wrong (and how we noticed):** TODO
- **With more time we would:** add yesterday's PM10 and humidity, compare several stations,
  and test with real weather forecasts.
""")
