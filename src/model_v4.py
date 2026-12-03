import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

df = pd.read_csv("data/laps_multi.csv")
pace = df.groupby(["race", "driver_number"])["lap_duration"].transform("median")
y = df["lap_duration"] - pace

df["is_soft"] = (df["compound"] == "SOFT").astype(int)
df["is_med"] = (df["compound"] == "MEDIUM").astype(int)
df["soft_x_life"] = df["is_soft"] * df["tyre_life"]
df["med_x_life"] = df["is_med"] * df["tyre_life"]
FEATURES = ["tyre_life", "soft_x_life", "med_x_life", "is_soft", "is_med", "lap_number"]

print("Leave-one-race-out (seconds per lap, lower is better):")
for race in df["race"].unique():
    test = df["race"] == race
    m = LinearRegression().fit(df.loc[~test, FEATURES], y[~test])
    mae = mean_absolute_error(y[test], m.predict(df.loc[test, FEATURES]))
    base_map = y[~test].groupby(df.loc[~test, "compound"]).mean()
    base = mean_absolute_error(y[test], df.loc[test, "compound"].map(base_map))
    print(f"{race}: MAE {mae:.3f}  baseline {base:.3f}")

m = LinearRegression().fit(df[FEATURES], y)
c = dict(zip(FEATURES, m.coef_))
print("\nSlopes fitted on all races (s lost per lap of tyre age):")
print(f"HARD   {c['tyre_life']:+.3f}")
print(f"MEDIUM {c['tyre_life'] + c['med_x_life']:+.3f}")
print(f"SOFT   {c['tyre_life'] + c['soft_x_life']:+.3f}")
print(f"lap_number {c['lap_number']:+.4f}")
