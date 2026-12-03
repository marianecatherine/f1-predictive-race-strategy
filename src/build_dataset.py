import os
import time
import requests
import pandas as pd

BASE = "https://api.openf1.org/v1"
RACES = [(2023, "Bahrain"), (2023, "Saudi Arabia"), (2023, "Spain"), (2023, "Hungary")]


def get(endpoint, **params):
    time.sleep(1)
    r = requests.get(f"{BASE}/{endpoint}", params=params, timeout=30)
    r.raise_for_status()
    return pd.DataFrame(r.json())


def build_race(year, country):
    s = get("sessions", year=year, country_name=country, session_name="Race")
    key = int(s.iloc[0]["session_key"])
    laps = get("laps", session_key=key)
    stints = get("stints", session_key=key)
    stints["lap_end"] = stints["lap_end"].fillna(laps["lap_number"].max())
    stints["tyre_age_at_start"] = stints["tyre_age_at_start"].fillna(0)
    df = laps.merge(stints, on="driver_number", suffixes=("", "_stint"))
    df = df[(df["lap_number"] >= df["lap_start"]) & (df["lap_number"] <= df["lap_end"])]
    df["tyre_life"] = df["tyre_age_at_start"] + (df["lap_number"] - df["lap_start"])
    df = df[df["lap_duration"].notna() & (df["lap_number"] > 1)]
    df = df[~df["is_pit_out_lap"].fillna(False).astype(bool)]
    last = df.groupby("driver_number")["stint_number"].transform("max")
    df = df[~((df["lap_number"] == df["lap_end"]) & (df["stint_number"] < last))]
    df = df[df["lap_duration"] < df["lap_duration"].median() * 1.05]
    df["race"] = f"{year} {country}"
    cols = ["race", "driver_number", "lap_number", "lap_duration", "compound", "tyre_life", "stint_number"]
    return df[cols]

parts = []
for year, country in RACES:
    try:
        part = build_race(year, country)
        print(f"{country}: {len(part)} laps", part["compound"].value_counts().to_dict())
        parts.append(part)
    except Exception as e:
        print(f"{country}: FAILED ({e})")

os.makedirs("data", exist_ok=True)
pd.concat(parts).to_csv("data/laps_multi.csv", index=False)
print("Saved data/laps_multi.csv")
