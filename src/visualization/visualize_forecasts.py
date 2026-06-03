import pandas as pd
import numpy as np

from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import MinMaxScaler

import tensorflow as tf

# =========================================================
# LOAD DATA
# =========================================================

INPUT_PATH = Path(
    "data/processed/final_weather_dataset.csv"
)

print("Loading dataset...")

df = pd.read_csv(
    INPUT_PATH,
    parse_dates=["DATE"]
)

df.set_index("DATE", inplace=True)

print("\nDataset loaded successfully!")

# =========================================================
# FEATURES
# =========================================================

features = [
    "temperature",
    "humidity",
    "precipitation",
    "pressure",
    "wind_speed",
    "solar_radiation"
]

data = df[features]

# =========================================================
# CORRELATION HEATMAP
# =========================================================

print("\nGenerating correlation heatmap...")

plt.figure(figsize=(10, 8))

sns.heatmap(
    data.corr(),
    annot=True,
    cmap="coolwarm"
)

plt.title("Weather Feature Correlation Heatmap")

plt.tight_layout()

plt.show()

# =========================================================
# SCALING
# =========================================================

print("\nScaling dataset...")

scaler = MinMaxScaler()

scaled_data = scaler.fit_transform(data)

# =========================================================
# CREATE SEQUENCES
# =========================================================

print("\nCreating sequences...")

SEQUENCE_LENGTH = 30

X = []
y = []

for i in range(SEQUENCE_LENGTH, len(scaled_data)):

    X.append(
        scaled_data[
            i - SEQUENCE_LENGTH:i
        ]
    )

    y.append(
        scaled_data[i, 0]
    )

X = np.array(X)
y = np.array(y)

print(f"\nTotal sequences created: {len(X)}")

# =========================================================
# TRAIN TEST SPLIT
# =========================================================

split_index = int(len(X) * 0.8)

X_train = X[:split_index]
X_test = X[split_index:]

y_train = y[:split_index]
y_test = y[split_index:]

print("\nTrain-test split completed!")

print(f"Training samples: {len(X_train)}")
print(f"Testing samples: {len(X_test)}")

# =========================================================
# BUILD LSTM MODEL
# =========================================================

print("\nBuilding LSTM model...")

model = tf.keras.Sequential([

    tf.keras.layers.LSTM(
        64,
        return_sequences=True,
        input_shape=(
            X_train.shape[1],
            X_train.shape[2]
        )
    ),

    tf.keras.layers.Dropout(0.2),

    tf.keras.layers.LSTM(32),

    tf.keras.layers.Dropout(0.2),

    tf.keras.layers.Dense(1)

])

# =========================================================
# COMPILE MODEL
# =========================================================

model.compile(
    optimizer='adam',
    loss='mse',
    metrics=['mae']
)

model.summary()

# =========================================================
# TRAIN MODEL
# =========================================================

print("\nTraining LSTM model...")

history = model.fit(
    X_train,
    y_train,
    epochs=20,
    batch_size=32,
    validation_data=(X_test, y_test),
    verbose=1
)

# =========================================================
# TRAINING LOSS CURVE
# =========================================================

print("\nGenerating training loss curve...")

plt.figure(figsize=(10, 5))

plt.plot(
    history.history['loss'],
    label='Training Loss'
)

plt.plot(
    history.history['val_loss'],
    label='Validation Loss'
)

plt.title("LSTM Training Loss")

plt.xlabel("Epoch")

plt.ylabel("Loss")

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.show()

# =========================================================
# PREDICTIONS
# =========================================================

print("\nGenerating predictions...")

y_pred = model.predict(X_test)

# =========================================================
# INVERSE SCALING
# =========================================================

dummy_test = np.zeros(
    (len(y_test), len(features))
)

dummy_pred = np.zeros(
    (len(y_pred), len(features))
)

dummy_test[:, 0] = y_test

dummy_pred[:, 0] = y_pred.flatten()

y_test_actual = scaler.inverse_transform(
    dummy_test
)[:, 0]

y_pred_actual = scaler.inverse_transform(
    dummy_pred
)[:, 0]

# =========================================================
# ACTUAL VS PREDICTED
# =========================================================

print("\nGenerating prediction visualization...")

plt.figure(figsize=(14, 6))

plt.plot(
    y_test_actual,
    label='Actual Temperature'
)

plt.plot(
    y_pred_actual,
    label='Predicted Temperature'
)

plt.title("Actual vs Predicted Temperature")

plt.xlabel("Time")

plt.ylabel("Temperature")

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.show()

# =========================================================
# FUTURE FORECAST
# =========================================================

print("\nGenerating future forecast...")

last_sequence = scaled_data[-SEQUENCE_LENGTH:]

future_predictions = []

current_sequence = last_sequence.copy()

for _ in range(30):

    prediction = model.predict(
        current_sequence.reshape(
            1,
            SEQUENCE_LENGTH,
            len(features)
        ),
        verbose=0
    )

    future_predictions.append(
        prediction[0, 0]
    )

    next_row = current_sequence[-1].copy()

    next_row[0] = prediction[0, 0]

    current_sequence = np.vstack([
        current_sequence[1:],
        next_row
    ])

# =========================================================
# INVERSE SCALE FUTURE FORECAST
# =========================================================

future_dummy = np.zeros(
    (len(future_predictions), len(features))
)

future_dummy[:, 0] = future_predictions

future_temp_predictions = scaler.inverse_transform(
    future_dummy
)[:, 0]

# =========================================================
# FUTURE FORECAST PLOT
# =========================================================

print("\nGenerating future forecast visualization...")

plt.figure(figsize=(12, 5))

plt.plot(
    future_temp_predictions,
    marker='o'
)

plt.title("30-Day Future Temperature Forecast")

plt.xlabel("Future Days")

plt.ylabel("Predicted Temperature")

plt.grid(True)

plt.tight_layout()

plt.show()

# =========================================================
# ANOMALY DETECTION
# =========================================================

print("\nGenerating anomaly visualization...")

threshold = np.mean(y_test_actual) + (
    2 * np.std(y_test_actual)
)

anomalies = y_test_actual > threshold

plt.figure(figsize=(14, 6))

plt.plot(
    y_test_actual,
    label='Temperature'
)

plt.scatter(
    np.where(anomalies)[0],
    y_test_actual[anomalies],
    label='Anomalies'
)

plt.title("Temperature Anomaly Detection")

plt.xlabel("Time")

plt.ylabel("Temperature")

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.show()

# =========================================================
# COMPLETED
# =========================================================

print("\nVisualization pipeline completed successfully!")
# =========================================================
# SAVE MODEL
# =========================================================

model.save("saved_models/weather_lstm_model.keras")

print("\nModel saved successfully!")