import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupShuffleSplit

df = pd.read_csv("data/laps_corrected.csv")
df = df[df["compound"].isin(["SOFT", "HARD"])].copy()
df["is_soft"] = (df["compound"] == "SOFT").astype(int)

# Remove each driver's own pace level so the model sees tyre effect, not car speed
pace = df.groupby("driver_number")["lap_time_fuel_corrected"].transform("median")
df["lap_vs_driver"] = df["lap_time_fuel_corrected"] - pace

X = df[["tyre_life", "is_soft"]]
y = df["lap_vs_driver"]

splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
train_idx, test_idx = next(splitter.split(X, y, groups=df["driver_number"]))
X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
print("Train laps:", len(X_train), " Test laps:", len(X_test))

print("Spread of test target (std, s):", round(y_test.std(), 3))

baseline = y_train.groupby(X_train["is_soft"]).mean()
base_pred = X_test["is_soft"].map(baseline)
print("\nMean absolute error (seconds per lap, lower is better):")
print(f"Baseline (average per compound): {mean_absolute_error(y_test, base_pred):.3f}")

lin = LinearRegression().fit(X_train, y_train)
print(f"Linear regression:               {mean_absolute_error(y_test, lin.predict(X_test)):.3f}")

rf = RandomForestRegressor(n_estimators=200, min_samples_leaf=5, random_state=42)
rf.fit(X_train, y_train)
print(f"Random forest:                   {mean_absolute_error(y_test, rf.predict(X_test)):.3f}")
