import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# =========================================================
# FILE PATHS
# =========================================================

INPUT_PATH = Path("data/processed/final_weather_dataset.csv")

OUTPUT_DIR = Path("outputs/plots")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# =========================================================
# LOAD DATA
# =========================================================

print("Loading feature-engineered dataset...")

df = pd.read_csv(INPUT_PATH, parse_dates=["DATE"])

print("\nDataset loaded successfully!")

# =========================================================
# BASIC INFO
# =========================================================

print("\nDataset Shape:")
print(df.shape)

print("\nColumns:")
print(df.columns)

print("\nStatistical Summary:")
print(df.describe())

# =========================================================
# SET DATE INDEX
# =========================================================

df.set_index("DATE", inplace=True)

# =========================================================
# CORRELATION MATRIX
# =========================================================

print("\nGenerating correlation matrix...")

corr = df.corr(numeric_only=True)

plt.figure(figsize=(14, 10))

plt.imshow(corr, cmap='coolwarm', aspect='auto')

plt.colorbar()

plt.xticks(range(len(corr.columns)), corr.columns, rotation=90)
plt.yticks(range(len(corr.columns)), corr.columns)

plt.title("Feature Correlation Matrix")

plt.tight_layout()

plt.savefig(OUTPUT_DIR / "correlation_matrix.png")

plt.close()

# =========================================================
# TEMPERATURE TREND
# =========================================================

print("Generating temperature trend plot...")

plt.figure(figsize=(14, 6))

plt.plot(df.index, df["temperature"])

plt.title("Temperature Trend Over Time")
plt.xlabel("Date")
plt.ylabel("Temperature")

plt.tight_layout()

plt.savefig(OUTPUT_DIR / "temperature_trend.png")

plt.close()

# =========================================================
# RAINFALL DISTRIBUTION
# =========================================================

print("Generating rainfall distribution plot...")

plt.figure(figsize=(10, 6))

plt.hist(df["precipitation"], bins=50)

plt.title("Rainfall Distribution")
plt.xlabel("Precipitation")
plt.ylabel("Frequency")

plt.tight_layout()

plt.savefig(OUTPUT_DIR / "rainfall_distribution.png")

plt.close()

# =========================================================
# EXTREME WEATHER COUNT
# =========================================================

print("Generating extreme weather analysis...")

extreme_counts = df["extreme_weather"].value_counts()

plt.figure(figsize=(6, 6))

plt.bar(extreme_counts.index.astype(str), extreme_counts.values)

plt.title("Extreme Weather Event Distribution")
plt.xlabel("Class")
plt.ylabel("Count")

plt.tight_layout()

plt.savefig(OUTPUT_DIR / "extreme_weather_distribution.png")

plt.close()

# =========================================================
# MONTHLY TEMPERATURE ANALYSIS
# =========================================================

print("Generating seasonal analysis...")

monthly_temp = df.groupby("month")["temperature"].mean()

plt.figure(figsize=(10, 6))

plt.plot(monthly_temp.index, monthly_temp.values, marker='o')

plt.title("Average Monthly Temperature")
plt.xlabel("Month")
plt.ylabel("Temperature")

plt.grid(True)

plt.tight_layout()

plt.savefig(OUTPUT_DIR / "monthly_temperature.png")

plt.close()

# =========================================================
# SUMMARY
# =========================================================

print("\nEDA Completed Successfully!")

print(f"\nPlots saved to: {OUTPUT_DIR}")