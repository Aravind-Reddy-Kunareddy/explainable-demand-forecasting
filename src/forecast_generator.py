
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


MODEL_PATH = Path(
    "outputs/model_training/model_artifacts/random_forest.pkl"
)

FEATURE_PATH = Path(
    "outputs/forecast_pipeline/feature_columns.csv"
)

OUTPUT_DIR = Path("outputs/demand_forecasting")


def generate_forecast(
    historical_df,
    forecast_days=30,
    date_column="date",
    target_column="sales_quantity"
):
    """
    Generate recursive daily demand forecasts.

    Saves predictions along with all model input features
    required for future SHAP explainability.
    """

    if historical_df is None or historical_df.empty:
        raise ValueError("Historical dataset is empty.")

    if not isinstance(forecast_days, (int, np.integer)):
        raise ValueError("Forecast days must be an integer.")

    if not 7 <= forecast_days <= 90:
        raise ValueError(
            "Forecast duration must be between 7 and 90 days."
        )

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Random Forest model not found. Train models first."
        )

    if not FEATURE_PATH.exists():
        raise FileNotFoundError(
            "Feature columns file not found."
        )

    data = historical_df.copy()

    if date_column not in data.columns:
        raise ValueError(
            f"Date column '{date_column}' not found."
        )

    if target_column not in data.columns:
        raise ValueError(
            f"Target column '{target_column}' not found."
        )

    data[date_column] = pd.to_datetime(
        data[date_column],
        errors="coerce"
    )

    data[target_column] = pd.to_numeric(
        data[target_column],
        errors="coerce"
    )

    data = data.dropna(
        subset=[date_column, target_column]
    ).copy()

    if data.empty:
        raise ValueError("No valid historical records available.")

    group_columns = [
        col for col in ["product_id", "store_id"]
        if col in data.columns
    ]

    model = joblib.load(MODEL_PATH)

    feature_file = pd.read_csv(FEATURE_PATH)

    if "feature" in feature_file.columns:
        feature_columns = feature_file["feature"].tolist()
    else:
        feature_columns = feature_file.iloc[:, 0].tolist()

    feature_columns = [
        col for col in feature_columns
        if col != target_column
    ]

    event_features = [
        col for col in feature_columns
        if "event" in col.lower()
    ]

    if event_features:
        raise ValueError(
            "The model contains event-related features. "
            "Check the feature pipeline and retrain the model."
        )

    required_features = [
        "day",
        "month",
        "year",
        "day_of_week",
        "week_of_year",
        "is_weekend",
        "lag_7",
        "lag_14",
        "lag_28",
        "rolling_mean_7",
        "rolling_std_7",
        "rolling_mean_28",
        "rolling_std_28"
    ]

    missing_required = [
        col for col in required_features
        if col not in feature_columns
    ]

    if missing_required:
        raise ValueError(
            f"Required model features are missing: {missing_required}"
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    forecasts = []

    if group_columns:
        groups = data.groupby(
            group_columns,
            sort=False,
            dropna=False
        )
    else:
        groups = [(None, data)]

    for group_key, group_data in groups:

        group_data = group_data.sort_values(
            date_column
        ).copy()

        history = group_data[
            [date_column, target_column]
        ].tail(28).copy()

        if len(history) < 28:
            raise ValueError(
                "At least 28 historical daily observations "
                "are required for forecasting."
            )

        last_date = history[date_column].max()

        group_values = {}

        if group_columns:

            if len(group_columns) == 1:
                group_values[group_columns[0]] = group_key

            else:
                group_values = dict(
                    zip(group_columns, group_key)
                )

        for step in range(1, forecast_days + 1):

            next_date = last_date + pd.Timedelta(days=1)

            sales_history = history[
                target_column
            ].to_numpy(dtype=float)

            # Generate all 13 forecasting features

            row = {
                "day": next_date.day,
                "month": next_date.month,
                "year": next_date.year,
                "day_of_week": next_date.dayofweek,
                "week_of_year": int(
                    next_date.isocalendar().week
                ),
                "is_weekend": int(
                    next_date.dayofweek >= 5
                ),
                "lag_7": sales_history[-7],
                "lag_14": sales_history[-14],
                "lag_28": sales_history[-28],
                "rolling_mean_7": np.mean(
                    sales_history[-7:]
                ),
                "rolling_std_7": np.std(
                    sales_history[-7:], ddof=1
                ),
                "rolling_mean_28": np.mean(
                    sales_history[-28:]
                ),
                "rolling_std_28": np.std(
                    sales_history[-28:], ddof=1
                )
            }

            X_future = pd.DataFrame(
                [[row[col] for col in feature_columns]],
                columns=feature_columns
            )

            prediction = float(
                model.predict(X_future)[0]
            )

            prediction = max(0, prediction)

            # IMPORTANT: Save the features with the prediction

            forecast_row = {
                date_column: next_date,
                "predicted_sales": prediction,
                **group_values,
                **row
            }

            forecasts.append(forecast_row)

            # Update history using the predicted sales

            history = pd.concat(
                [
                    history,
                    pd.DataFrame({
                        date_column: [next_date],
                        target_column: [prediction]
                    })
                ],
                ignore_index=True
            )

            history = history.tail(28)

            last_date = next_date

    forecast_df = pd.DataFrame(forecasts)

    # Save complete forecast with explainability features

    output_path = OUTPUT_DIR / "future_forecast.csv"

    forecast_df.to_csv(
        output_path,
        index=False
    )

    print("FORECAST GENERATION COMPLETED")
    print("Forecast days:", forecast_days)
    print("Total forecast records:", len(forecast_df))
    print("Forecast columns:", forecast_df.columns.tolist())
    print("First forecast date:", forecast_df[date_column].min())
    print("Last forecast date:", forecast_df[date_column].max())
    print("Saved to:", output_path)

    return forecast_df
