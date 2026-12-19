"""Recalculate the three tests from the daily measurements."""

from scipy import stats

from tools import load_data


def run_tests(data):
    pm10 = data["pm10_ug_m3"]
    heating = data["heating_season"]
    seasons = stats.ttest_ind(pm10[heating], pm10[~heating], equal_var=False)

    weekdays = [group["pm10_ug_m3"] for _, group in data.groupby("day_of_week")]
    weekday_test = stats.f_oneway(*weekdays)

    wind = stats.pearsonr(data["wind_kmh"], pm10)
    return {
        "Welch t-test": seasons,
        "One-way ANOVA": weekday_test,
        "Pearson correlation test": wind,
    }


if __name__ == "__main__":
    for name, result in run_tests(load_data()).items():
        print(name, "statistic =", result.statistic, "p =", result.pvalue)
