from pathlib import Path

import pandas as pd
from ucimlrepo import fetch_ucirepo


try:
    concrete = fetch_ucirepo(id=165)
    print(concrete.metadata)
    print(concrete.variables)
    X = concrete.data.features.copy()
    y = concrete.data.targets.iloc[:, 0]
except ConnectionError:
    # The UCI metadata service sometimes fails even when its data file works.
    url = "https://archive.ics.uci.edu/static/public/165/data.csv"
    table = pd.read_csv(url)
    print("UCI metadata service unavailable; read the official data CSV:", url)
    print("Concrete Compressive Strength, UCI dataset 165; 1030 tests.")
    print("Variables from the downloaded file:\n", table.dtypes.to_string())
    X = table.iloc[:, :8].copy()
    y = table.iloc[:, 8]

X.columns = [
    "cement", "slag", "ash", "water", "superplastic",
    "coarse_agg", "fine_agg", "age",
]
y = y.rename("strength")

Path("data").mkdir(exist_ok=True)
X.assign(strength=y).to_csv("data/concrete.csv", index=False)
print("Saved", len(X), "concrete tests to data/concrete.csv")
