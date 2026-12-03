import requests
import pandas as pd

BASE = "https://api.openf1.org/v1"


def get(endpoint, **params):
    r = requests.get(f"{BASE}/{endpoint}", params=params, timeout=30)
    r.raise_for_status()
    return pd.DataFrame(r.json())


sessions = get("sessions", year=2023, country_name="Bahrain", session_name="Race")
print(sessions[["session_key", "session_name", "country_name", "date_start"]])
session_key = int(sessions.iloc[0]["session_key"])

laps = get("laps", session_key=session_key)
stints = get("stints", session_key=session_key)

print("\nLAPS")
print(laps[["driver_number", "lap_number", "lap_duration", "is_pit_out_lap"]].head(10))
print("Total laps:", len(laps))

print("\nSTINTS")
print(stints.head(10))
