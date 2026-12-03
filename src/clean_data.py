import os
import requests
import pandas as pd

BASE = "https://api.openf1.org/v1"


def get(endpoint, **params):
    r = requests.get(f"{BASE}/{endpoint}", params=params, timeout=30)
    r.raise_for_status()
    return pd.DataFrame(r.json())


sessions = get("sessions", year=2023, country_name="Bahrain", session_name="Race")
session_key = int(sessions.iloc[0]["session_key"])

laps = get("laps", session_key=session_key)
stints = get("stints", session_key=session_key)

# Fill gaps so the last stint of each driver still works
stints["lap_end"] = stints["lap_end"].fillna(laps["lap_number"].max())
stints["tyre_age_at_start"] = stints["tyre_age_at_start"].fillna(0)

# 1. Attach each lap to the stint it belongs to
df = laps.merge(stints, on="driver_number", suffixes=("", "_stint"))
df = df[(df["lap_number"] >= df["lap_start"]) & (df["lap_number"] <= df["lap_end"])]

# 2. How old are the tyres on this lap?
df["tyre_life"] = df["tyre_age_at_start"] + (df["lap_number"] - df["lap_start"])

rows_before = len(df)

# 3. Remove bad laps
df = df[df["lap_duration"].notna()]
df = df[df["lap_number"] > 1]
df = df[~df["is_pit_out_lap"].fillna(False).astype(bool)]

last_stint = df.groupby("driver_number")["stint_number"].transform("max")
is_in_lap = (df["lap_number"] == df["lap_end"]) & (df["stint_number"] < last_stint)
df = df[~is_in_lap]

# 4. Keep only the columns we need
cols = ["driver_number", "lap_number", "lap_duration", "compound", "tyre_life", "stint_number"]
df = df[cols].sort_values(["driver_number", "lap_number"])

print("Rows before cleaning:", rows_before)
print("Rows after cleaning: ", len(df))
print()
print(df.head(10))
print()
print("Laps per tyre compound:")
print(df["compound"].value_counts())

os.makedirs("data", exist_ok=True)
df.to_csv("data/laps_clean.csv", index=False)
print("\nSaved to data/laps_clean.csv")
