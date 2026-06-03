import pandas as pd
from pathlib import Path

# =========================================================
# FILE PATHS
# =========================================================

INPUT_PATH = Path("data/processed/clean_weather_data.csv")
OUTPUT_PATH = Path("data/processed/final_weather_dataset.csv")

# =========================================================
# LOAD DATA
# =========================================================

print("Loading cleaned dataset...")

df = pd.read_csv(INPUT_PATH, parse_dates=["DATE"])

print("\nDataset loaded successfully!")

# =========================================================
# SET DATE INDEX
# =========================================================

df.set_index("DATE", inplace=True)

# =========================================================
# LAG FEATURES
# =========================================================

print("\nCreating lag features...")

lags = [1, 2, 3, 5, 7, 14, 21, 30]

for lag in lags:

    df[f"temp_lag_{lag}"] = (
        df["temperature"].shift(lag)
    )

    df[f"humidity_lag_{lag}"] = (
        df["humidity"].shift(lag)
    )

    df[f"rain_lag_{lag}"] = (
        df["precipitation"].shift(lag)
    )

# =========================================================
# ROLLING FEATURES
# =========================================================

print("Creating rolling statistics...")

# Temperature
df["temp_roll_mean_7"] = (
    df["temperature"].rolling(window=7).mean()
)

df["temp_roll_std_7"] = (
    df["temperature"].rolling(window=7).std()
)

# Rainfall
df["rain_roll_mean_7"] = (
    df["precipitation"].rolling(window=7).mean()
)

df["rain_roll_sum_7"] = (
    df["precipitation"].rolling(window=7).sum()
)

df["rain_roll_std_7"] = (
    df["precipitation"].rolling(window=7).std()
)

# Humidity
df["humidity_roll_mean_7"] = (
    df["humidity"].rolling(window=7).mean()
)

# Pressure
df["pressure_roll_mean_7"] = (
    df["pressure"].rolling(window=7).mean()
)

# Wind
df["wind_roll_mean_7"] = (
    df["wind_speed"].rolling(window=7).mean()
)

# =========================================================
# TIME FEATURES
# =========================================================

print("Creating time features...")

df["month"] = df.index.month
df["day"] = df.index.day
df["day_of_week"] = df.index.dayofweek
df["quarter"] = df.index.quarter

# =========================================================
# SEASON FEATURE
# =========================================================

def get_season(month):

    if month in [12, 1, 2]:
        return "Winter"

    elif month in [3, 4, 5]:
        return "Summer"

    elif month in [6, 7, 8, 9]:
        return "Monsoon"

    else:
        return "Post-Monsoon"

df["season"] = df["month"].apply(get_season)

# =========================================================
# INTERACTION FEATURES
# =========================================================

print("Creating interaction features...")

df["temp_humidity_interaction"] = (
    df["temperature"] * df["humidity"]
)

df["pressure_wind_interaction"] = (
    df["pressure"] * df["wind_speed"]
)

# =========================================================
# TARGET ENGINEERING
# =========================================================

print("Creating target variables...")

# Rain prediction target
df["rain_tomorrow"] = (
    df["precipitation"].shift(-1) > 0
).astype(int)

# Extreme weather target
df["extreme_weather"] = (
    (df["temperature"] > 40) |
    (df["precipitation"] > 50) |
    (df["wind_speed"] > 15)
).astype(int)

# =========================================================
# REMOVE NaN VALUES
# =========================================================

df.dropna(inplace=True)

# =========================================================
# SAVE FINAL DATASET
# =========================================================

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

df.to_csv(OUTPUT_PATH)

print("\nFinal feature-engineered dataset saved!")

print(f"\nSaved at: {OUTPUT_PATH}")

print("\nFinal Dataset Shape:")
print(df.shape)

print("\nFinal Columns:")
print(df.columns)