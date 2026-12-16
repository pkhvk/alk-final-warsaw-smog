"""tools.py - your data and your helper functions (TEMPLATE for the final project).

Replace the example below with YOUR data. Keep the function name load_data(): app.py uses it.
"""
import pandas as pd
from sklearn.datasets import load_diabetes


def load_data():
    """Read the raw data, clean it, return one clean table (a DataFrame).

    EXAMPLE ONLY: a built-in sklearn dataset, so that the template runs.
    Your version should look more like this:

        data = pd.read_csv("data/my_raw_data.csv")         # 1. read the raw file from the folder data/
        data = data.drop_duplicates()                        # 2. the same row twice -> keep one
        data["price"] = data["price"].str.replace(" ", "").astype(float)   # 3. "120 000" -> 120000.0
        data = data[data["price"] > 0]                       # 4. remove impossible values (say why in the README!)
        data["price_per_m2"] = data["price"] / data["m2"]   # 5. new columns
        return data
    """
    data = load_diabetes(as_frame=True).frame               # 442 patients, 10 measurements + "target"
    data = data.rename(columns={"target": "disease_progress"})
    data["sex"] = data["sex"].map(lambda value: "group A" if value > 0 else "group B")   # a category, for the t-test
    return data
