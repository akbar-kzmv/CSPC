import pandas as pd
from ucimlrepo import fetch_ucirepo


try:
    concrete = fetch_ucirepo(id=165)
    print(concrete.metadata)
    print(concrete.variables)
    X = concrete.data.features.copy()
    y = concrete.data.targets.iloc[:, 0]
except ConnectionError:
    url = "https://archive.ics.uci.edu/static/public/165/data.csv"
    table = pd.read_csv(url)
    print("UCI metadata service unavailable; using the official CSV.")
    X = table.iloc[:, :8].copy()
    y = table.iloc[:, 8]

X.columns = [
    "cement", "slag", "ash", "water", "superplastic",
    "coarse_agg", "fine_agg", "age",
]
y = y.rename("strength")

X.assign(strength=y).to_csv("concrete.csv", index=False)
print("Saved", len(X), "rows.")