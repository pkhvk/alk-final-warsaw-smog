"""models.py - part F of the project (Wiktor): the split, the baseline, logistic regression, the scores.

app.py (the website) and keras_part.ipynb (the Keras network) both import from here,
so they use exactly the same features, the same train/test split and the same metrics.

The model answers: will this day be a SMOG DAY (daily PM10 strictly above 50 µg/m³)?
It uses only that day's weather. load_data() in tools.py already makes the column smog_day.
"""
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["temperature_c", "wind_kmh", "rain_mm"]   # the weather of the day (the visitor enters a forecast)
TARGET = "smog_day"                                     # 1 = daily PM10 > 50 µg/m³, 0 = not
TEST_YEAR = 2025                                        # train on 2021-2024, test on 2025
THRESHOLD = 0.5                                         # balanced score >= this -> we raise a smog alert


def split_data(data):
    """Split in TIME, not at random: learn from 2021-2024, test on 2025.

    Neighbouring days are very similar (smog lasts several days). With a random split the model
    would be tested on days that sit between its training days, which is too easy.
    A whole year as the test set also contains every season, so it has winter smog days to find.
    """
    train = data[data["date"].dt.year < TEST_YEAR]
    test = data[data["date"].dt.year == TEST_YEAR]
    return train[FEATURES], test[FEATURES], train[TARGET], test[TARGET]


def train_models(X_train, y_train):
    """Return (baseline, logistic regression), both trained on the training years only."""
    baseline = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)   # always "no smog"
    # StandardScaler: every feature gets mean 0 and std 1 (learned from the training data only).
    # class_weight="balanced": smog days are rare (about 1 day in 7), so a missed smog day costs more
    # in training. Without it the model would almost never raise an alert.
    logreg = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced"))
    logreg.fit(X_train, y_train)
    return baseline, logreg


def fit_calibrator(data):
    """Fit a sigmoid once on historical scores from earlier training windows.

    In app.py, cache calibrator = models.fit_calibrator(data) alongside the models.
    For the final balanced logistic model and one or more rows in FEATURES order:
        margins = logistic.decision_function(forecast).reshape(-1, 1)
        probabilities = calibrator.predict_proba(margins)[:, 1]
    Keep using logistic.predict_proba(forecast)[:, 1] for the alert threshold.
    """
    train = data.loc[data["date"].dt.year.between(2021, TEST_YEAR - 1)].sort_values("date")
    if train["date"].duplicated().any():
        raise ValueError("Calibration requires one observation per day.")

    # The first block starts the training history. Each later block is scored
    # once, with both scaling and class weights learned only from earlier days.
    margins, labels = [], []
    for earlier, later in TimeSeriesSplit(n_splits=5).split(train):
        history, validation = train.iloc[earlier], train.iloc[later]
        _, model = train_models(history[FEATURES], history[TARGET])
        margins.append(model.decision_function(validation[FEATURES]))
        labels.append(validation[TARGET])

    # Give each day equal weight so the sigmoid reflects observed smog frequency.
    return LogisticRegression().fit(np.concatenate(margins).reshape(-1, 1), np.concatenate(labels))


def scores(y_true, y_predicted):
    """Accuracy, precision, recall and the four cells of the confusion matrix."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_predicted, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y_true, y_predicted),
        "precision": precision_score(y_true, y_predicted, zero_division=0),  # of our alerts, how many were right
        "recall": recall_score(y_true, y_predicted, zero_division=0),        # of the smog days, how many we caught
        "smog_days_caught": int(tp),
        "smog_days_missed": int(fn),
        "false_alarms": int(fp),
        "quiet_days_correct": int(tn),
    }


def evaluate(model, X_test, y_test, threshold=THRESHOLD):
    """Scores of a scikit-learn model on the test data at a chosen threshold."""
    alert_score = model.predict_proba(X_test)[:, 1]
    return scores(y_test, (alert_score >= threshold).astype(int))


def coefficients(logreg):
    """Logistic regression coefficients (scaled features): + = more smog, - = less smog."""
    return pd.Series(logreg[-1].coef_[0], index=FEATURES).sort_values()
