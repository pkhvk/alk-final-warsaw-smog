# Smog in Warsaw

[Open the interactive website](https://smog-in-warsaw.streamlit.app/)

## Research question

When is daily PM10 highest at one monitoring station in Warsaw? How well can temperature, wind and rain predict a day when PM10 exceeds 50 µg/m³?

## Hypothesis

We expect higher PM10 during the heating season (October to March), particularly on colder days with weaker wind. We expect a model using weather to catch more high-PM10 days than a baseline that predicts the most common class.

## How we collected the data

We used hourly PM10 readings from the [GIOŚ archive](https://powietrze.gios.gov.pl/pjp/archives) for 2021–2025. We found the [Warsaw station on al. Niepodległości](https://powietrze.gios.gov.pl/pjp/current/station_details/info/530) by its code, `MzWarAlNiepo`, because its column moved between Excel files. Each timestamp marks the end of an hour, so we counted midnight as the last reading of the previous day.

We downloaded daily ERA5 weather from [Open-Meteo](https://open-meteo.com/en/docs/historical-weather-api) and matched the dates in UTC+1. The [daily CSV](data/warsaw_pm10_weather_2021_2025.csv) keeps all 1,826 days. We left PM10 blank on 13 days with fewer than 18 hourly readings. [Our data notes](data/README.md) include links to the original files, the weather query and the count for each year.

[tools.py](tools.py) checks the dates and measurements in the daily CSV and labels smog days. We analysed 1,813 days at this roadside station. March had the highest monthly mean across the five years. We compared the two seasons with Welch's t-test, compared weekdays with one-way ANOVA and checked the link between wind and PM10 with Pearson's correlation. The [test results](results/statistical_tests.json) give each hypothesis and p-value.

### Rebuild the daily CSV

The website uses the CSV in this repository. To start with the original measurements, run these commands from the repository folder in a Python 3.12 environment.

```sh
python -m pip install pandas==3.1.2 openpyxl==3.1.5 requests
python build_daily_csv.py ../warsaw-sources --download
```

[build_daily_csv.py](build_daily_csv.py) downloads about 321 MB into a separate folder, checks the Excel headers and timestamps, and joins each daily mean to the weather for that date. It saves a second CSV there and compares every row with the one in this repository. The public archives can change over time.

To reuse local files, put `GIOS-2021.zip` through `GIOS-2025.zip` and `Open-Meteo-ERA5-2021-2025.csv` in that folder and omit `--download`. The [source links](data/README.md#files-and-sources) include the exact weather query.

## How we tested the models

We trained on 1,452 days in 2021–2024 and tested on 361 days in 2025. This let us test all four seasons on later dates. We used daily mean temperature, mean wind speed and total rainfall. The test used historical weather, so it leaves out errors in tomorrow's forecast.

In [models.py](models.py), the baseline always predicts the most common class, no smog. We scaled the weather inputs using the training data and gave rare smog days more weight in logistic regression. In [the Keras notebook](keras_part.ipynb), we trained a dense neural network on the same split with a sigmoid output and binary cross-entropy loss. We kept the last 291 training days for validation and fitted the network on the first 1,161.

We checked what share of smog days we caught (recall) and how often our alerts were right (precision). The [app](app.py) uses logistic regression for the forecast. It shows an estimated chance of smog and a separate alert score out of 100. To estimate the chance, we checked predictions against actual outcomes in five blocks of training dates. For each block we fitted the model on earlier days only. We use the weighted score to trigger alerts. Moving the alert threshold changes when we issue a warning. We still label a day as smoggy only when measured PM10 exceeds 50 µg/m³.

Logistic regression caught 33 of 36 smog days and Keras caught 32. Keras raised 109 false alarms and logistic regression raised 126. We chose logistic regression for the live forecast because recall was our main measure. [Test scores](results/keras_results.json)

## Run the app locally

Use Python 3.12 and run the commands from the repository folder.

### macOS or Linux

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

### Windows (PowerShell or Command Prompt)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

If `python --version` reports Python 3.12, you can also create the environment with `python -m venv .venv`.

For [the notebook](keras_part.ipynb), install `python -m pip install tensorflow==2.22.0 keras==3.16.0 ipykernel` in the same environment as the app. Choose that Python interpreter in Jupyter or VS Code and run the seven code cells in order. The notebook saves [the network](results/keras_model.keras), [the learning curve](results/keras_learning_curve.png) and [the comparison scores](results/keras_results.json). The app reads the chart and scores without loading or training the network.

To use the saved network on new weather data, run the first two notebook cells to recreate the scaler. Use the columns in `models.FEATURES` order and apply `scaler.transform` before calling the network. We fitted this scaler on the first 1,161 days.

## Who did what

- Yevhenii set up the repository, wrote the README and put the website release together, including the page layout and interactive controls.
- Filip uploaded the cleaned dataset, the data notes and `tools.py`, and added the three statistical tests.
- Wiktor wrote the [baseline, logistic regression and Keras network](https://github.com/pkhvk/alk-final-warsaw-smog/pull/1/commits) and first connected the models and results to the app.

## Cover images

The PM10 slider blends six illustrations of Warsaw from [assets/skyline](assets/skyline).

Radek Kołakowski took the previous cover photo, *Warszawski smog*, in November 2015. [Original photo](https://commons.wikimedia.org/wiki/File:Warszawski_smog_(22798350941).jpg) · [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/)
