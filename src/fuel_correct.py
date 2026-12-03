import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

FUEL_EFFECT = 0.05  # seconds gained per lap as fuel burns (an assumption)

df = pd.read_csv("data/laps_clean.csv")

limit = df["lap_duration"].median() * 1.05
before = len(df)
df = df[df["lap_duration"] < limit].copy()
print("Dropped slow laps:", before - len(df))

df["lap_time_fuel_corrected"] = df["lap_duration"] + FUEL_EFFECT * (df["lap_number"] - 1)

colors = {"SOFT": "red", "MEDIUM": "gold", "HARD": "gray"}
plt.figure(figsize=(8, 5))

print("\nSeconds lost per extra lap of tyre age:")
for compound, g in df.groupby("compound"):
    raw_slope = np.polyfit(g["tyre_life"], g["lap_duration"], 1)[0]
    slope, intercept = np.polyfit(g["tyre_life"], g["lap_time_fuel_corrected"], 1)
    print(f"{compound:7s} raw: {raw_slope:+.3f}   corrected: {slope:+.3f}   ({len(g)} laps)")
    c = colors.get(compound)
    plt.scatter(g["tyre_life"], g["lap_time_fuel_corrected"], s=12, alpha=0.5, color=c, label=compound)
    x = np.array([g["tyre_life"].min(), g["tyre_life"].max()])
    plt.plot(x, slope * x + intercept, color=c, linewidth=2)

plt.xlabel("Tyre life (laps)")
plt.ylabel("Fuel-corrected lap time (s)")
plt.title("Bahrain 2023: tyre degradation after fuel correction")
plt.legend()
plt.savefig("plots/fuel_corrected.png", dpi=150, bbox_inches="tight")

df.to_csv("data/laps_corrected.csv", index=False)
print("\nSaved plots/fuel_corrected.png and data/laps_corrected.csv")
