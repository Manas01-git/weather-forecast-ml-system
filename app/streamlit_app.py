import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error

import tensorflow as tf

# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="Weather Forecast ML System",
    page_icon="🌦",
    layout="wide"
)

# =========================================================
# TITLE
# =========================================================

st.title("🌦 AI Weather Forecast Dashboard")

st.markdown(
    """
    Interactive weather forecasting system using LSTM deep learning.
    """
)

# =========================================================
# SIDEBAR
# =========================================================

st.sidebar.title("Dashboard Controls")

forecast_days = st.sidebar.slider(
    "Forecast Days",
    min_value=1,
    max_value=30,
    value=7
)

sequence_length = st.sidebar.slider(
    "Sequence Length",
    min_value=7,
    max_value=60,
    value=30
)

# =========================================================
# FILE UPLOADER
# =========================================================

uploaded_file = st.file_uploader(
    "Upload Weather Dataset CSV",
    type=["csv"]
)

# =========================================================
# MAIN LOGIC
# =========================================================

if uploaded_file is not None:

    # =====================================================
    # LOAD DATA
    # =====================================================

    df = pd.read_csv(uploaded_file)

    st.success("Dataset uploaded successfully!")

    # =====================================================
    # DATA PREVIEW
    # =====================================================

    st.subheader("Dataset Preview")

    st.dataframe(df.head())

    # =====================================================
    # DATASET INFO
    # =====================================================

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Dataset Shape")

        st.write(df.shape)

    with col2:

        st.subheader("Dataset Columns")

        st.write(df.columns.tolist())

    # =====================================================
    # FEATURE MAPPING
    # =====================================================

    feature_mapping = {

        "temperature": "T2M",

        "humidity": "RH2M",

        "precipitation": "PRECTOTCORR",

        "pressure": "PS",

        "wind_speed": "WS2M",

        "solar_radiation": "ALLSKY_SFC_SW_DWN"

    }

    # =====================================================
    # CHECK REQUIRED COLUMNS
    # =====================================================

    required_columns = list(
        feature_mapping.values()
    )

    missing_columns = [

        col for col in required_columns

        if col not in df.columns

    ]

    if len(missing_columns) > 0:

        st.error(
            f"Missing columns: {missing_columns}"
        )

    else:

        # =================================================
        # SELECT DATA
        # =================================================

        data = df[required_columns]

        # =================================================
        # TEMPERATURE VISUALIZATION
        # =================================================

        st.subheader("Temperature Trend")

        fig = px.line(
            df,
            y="T2M",
            title="Temperature Trend"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        # =================================================
        # CORRELATION HEATMAP
        # =================================================

        st.subheader("Feature Correlation Heatmap")

        correlation_matrix = data.corr()

        heatmap = go.Figure(
            data=go.Heatmap(
                z=correlation_matrix.values,
                x=correlation_matrix.columns,
                y=correlation_matrix.columns
            )
        )

        st.plotly_chart(
            heatmap,
            use_container_width=True
        )

        # =================================================
        # SCALING
        # =================================================

        scaler = MinMaxScaler()

        scaled_data = scaler.fit_transform(data)

        # =================================================
        # CREATE SEQUENCES
        # =================================================

        X = []
        y = []

        for i in range(
            sequence_length,
            len(scaled_data)
        ):

            X.append(
                scaled_data[
                    i-sequence_length:i
                ]
            )

            y.append(
                scaled_data[i, 0]
            )

        X = np.array(X)
        y = np.array(y)

        # =================================================
        # TRAIN TEST SPLIT
        # =================================================

        split_index = int(
            len(X) * 0.8
        )

        X_train = X[:split_index]
        X_test = X[split_index:]

        y_train = y[:split_index]
        y_test = y[split_index:]

        # =================================================
        # BUILD MODEL
        # =================================================

        st.subheader("Training LSTM Model")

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

        model.compile(
            optimizer="adam",
            loss="mse",
            metrics=["mae"]
        )

        # =================================================
        # TRAIN MODEL
        # =================================================

        history = model.fit(
            X_train,
            y_train,
            epochs=5,
            batch_size=32,
            validation_data=(
                X_test,
                y_test
            ),
            verbose=0
        )

        st.success(
            "Model training completed!"
        )

        # =================================================
        # LOSS CURVE
        # =================================================

        st.subheader("Training Loss Curve")

        loss_df = pd.DataFrame({

            "Training Loss":
            history.history["loss"],

            "Validation Loss":
            history.history["val_loss"]

        })

        st.line_chart(loss_df)

        # =================================================
        # PREDICTIONS
        # =================================================

        y_pred = model.predict(
            X_test,
            verbose=0
        )

        # =================================================
        # INVERSE SCALING
        # =================================================

        dummy_test = np.zeros(
            (
                len(y_test),
                len(required_columns)
            )
        )

        dummy_pred = np.zeros(
            (
                len(y_pred),
                len(required_columns)
            )
        )

        dummy_test[:, 0] = y_test

        dummy_pred[:, 0] = y_pred.flatten()

        y_test_actual = scaler.inverse_transform(
            dummy_test
        )[:, 0]

        y_pred_actual = scaler.inverse_transform(
            dummy_pred
        )[:, 0]

        # =================================================
        # METRICS
        # =================================================

        mae = mean_absolute_error(
            y_test_actual,
            y_pred_actual
        )

        rmse = np.sqrt(
            mean_squared_error(
                y_test_actual,
                y_pred_actual
            )
        )

        # =================================================
        # METRIC CARDS
        # =================================================

        st.subheader("Model Metrics")

        metric1, metric2 = st.columns(2)

        with metric1:

            st.metric(
                "MAE",
                round(mae, 2)
            )

        with metric2:

            st.metric(
                "RMSE",
                round(rmse, 2)
            )

        # =================================================
        # ACTUAL VS PREDICTED
        # =================================================

        st.subheader(
            "Actual vs Predicted Temperature"
        )

        prediction_df = pd.DataFrame({

            "Actual Temperature":
            y_test_actual,

            "Predicted Temperature":
            y_pred_actual

        })

        st.line_chart(prediction_df)

        # =================================================
        # FUTURE FORECAST
        # =================================================

        st.subheader(
            f"{forecast_days}-Day Forecast"
        )

        last_sequence = scaled_data[
            -sequence_length:
        ]

        future_predictions = []

        current_sequence = last_sequence.copy()

        for _ in range(forecast_days):

            prediction = model.predict(

                current_sequence.reshape(

                    1,

                    sequence_length,

                    len(required_columns)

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

        # =================================================
        # INVERSE SCALE FORECAST
        # =================================================

        future_dummy = np.zeros(

            (
                len(future_predictions),
                len(required_columns)
            )

        )

        future_dummy[:, 0] = future_predictions

        future_temp_predictions = scaler.inverse_transform(
            future_dummy
        )[:, 0]

        forecast_df = pd.DataFrame({

            "Day": np.arange(
                1,
                forecast_days + 1
            ),

            "Forecast Temperature":
            future_temp_predictions

        })

        future_fig = px.line(

            forecast_df,

            x="Day",

            y="Forecast Temperature",

            markers=True,

            title="Future Temperature Forecast"

        )

        st.plotly_chart(
            future_fig,
            use_container_width=True
        )

        # =================================================
        # ANOMALY DETECTION
        # =================================================

        st.subheader(
            "Temperature Anomaly Detection"
        )

        threshold = np.mean(
            y_test_actual
        ) + (
            2 * np.std(y_test_actual)
        )

        anomalies = y_test_actual > threshold

        anomaly_df = pd.DataFrame({

            "Temperature":
            y_test_actual,

            "Anomaly":
            anomalies

        })

        anomaly_fig = px.scatter(

            anomaly_df,

            y="Temperature",

            color="Anomaly",

            title="Detected Temperature Anomalies"

        )

        st.plotly_chart(
            anomaly_fig,
            use_container_width=True
        )

        # =================================================
        # SAVE MODEL
        # =================================================

        model.save(
            "saved_models/weather_lstm_model.keras"
        )

        st.success(
            "Model saved successfully!"
        )

else:

    st.info(
        "Please upload a weather CSV dataset."
    )