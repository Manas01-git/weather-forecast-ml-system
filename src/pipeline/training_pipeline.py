import pandas as pd
from pathlib import Path

from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

# =========================================================
# FILE PATH
# =========================================================

INPUT_PATH = Path("data/processed/final_weather_dataset.csv")

# =========================================================
# LOAD DATA
# =========================================================

print("Loading final feature-engineered dataset...")

df = pd.read_csv(INPUT_PATH, parse_dates=["DATE"])

print("\nDataset loaded successfully!")

# =========================================================
# SET DATE INDEX
# =========================================================

df.set_index("DATE", inplace=True)

# =========================================================
# DEFINE TARGETS
# =========================================================

# Regression target
REGRESSION_TARGET = "temperature"

# Classification target
CLASSIFICATION_TARGET = "rain_tomorrow"

# =========================================================
# REMOVE TARGET LEAKAGE
# =========================================================

feature_columns = [
    col for col in df.columns
    if col not in [
        REGRESSION_TARGET,
        CLASSIFICATION_TARGET
    ]
]

X = df[feature_columns]

y_reg = df[REGRESSION_TARGET]

y_clf = df[CLASSIFICATION_TARGET]

# =========================================================
# ENCODE CATEGORICAL FEATURES
# =========================================================

print("\nEncoding categorical variables...")

X = pd.get_dummies(X, columns=["season"], drop_first=True)

# =========================================================
# SCALING
# =========================================================

print("\nApplying feature scaling...")

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

# =========================================================
# TIME SERIES SPLIT
# =========================================================

print("\nCreating TimeSeriesSplit folds...")

tscv = TimeSeriesSplit(n_splits=5)

# =========================================================
# DISPLAY SPLITS
# =========================================================

for fold, (train_idx, test_idx) in enumerate(tscv.split(X_scaled)):

    print(f"\nFold {fold + 1}")

    print(f"Train Size: {len(train_idx)}")

    print(f"Test Size: {len(test_idx)}")

# =========================================================
# SUMMARY
# =========================================================

print("\nTraining pipeline initialized successfully!")

print("\nFeature Matrix Shape:")
print(X.shape)

print("\nRegression Target Shape:")
print(y_reg.shape)

print("\nClassification Target Shape:")
print(y_clf.shape)