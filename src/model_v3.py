import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupShuffleSplit

df = pd.read_csv("data/laps_corrected.csv")
df = df[df["compound"].isin(["SOFT", "HARD"])].copy()
df["is_soft"] = (df["compound"] == "SOFT").astype(int)
df["soft_x_life"] = df["is_soft"] * df["tyre_life"]

pace = df.groupby("driver_number")["lap_time_fuel_corrected"].transform("median")
df["lap_vs_driver"] = df["lap_time_fuel_corrected"] - pace
y = df["lap_vs_driver"]

splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
train_idx, test_idx = next(splitter.split(df, y, groups=df["driver_number"]))

def run(features, label):
    X = df[features]
    m = LinearRegression().fit(X.iloc[train_idx], y.iloc[train_idx])
    mae = mean_absolute_error(y.iloc[test_idx], m.predict(X.iloc[test_idx]))
    print(f"\n{label}: MAE {mae:.3f}")
    for name, c in zip(features, m.coef_):
        print(f"  {name:12s} {c:+.4f}")

run(["tyre_life", "is_soft", "soft_x_life"], "Per-compound slopes")
run(["tyre_life", "is_soft", "soft_x_life", "lap_number"], "Plus lap_number")
