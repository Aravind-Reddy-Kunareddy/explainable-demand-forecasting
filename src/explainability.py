
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap


MODEL_PATH = Path(
    "outputs/model_training/model_artifacts/random_forest.pkl"
)

FORECAST_PATH = Path(
    "outputs/demand_forecasting/future_forecast.csv"
)

FEATURE_PATH = Path(
    "outputs/forecast_pipeline/feature_columns.csv"
)


def load_explainability_data():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Random Forest model not found. Train the models first."
        )

    if not FORECAST_PATH.exists():
        raise FileNotFoundError(
            "Future forecast not found. Generate forecasts first."
        )

    if not FEATURE_PATH.exists():
        raise FileNotFoundError(
            "Feature columns file not found."
        )

    model = joblib.load(MODEL_PATH)
    forecast_df = pd.read_csv(FORECAST_PATH)
    feature_df = pd.read_csv(FEATURE_PATH)

    if "feature" in feature_df.columns:
        feature_columns = feature_df["feature"].tolist()
    else:
        feature_columns = feature_df.iloc[:, 0].tolist()

    feature_columns = [
        col for col in feature_columns
        if col != "sales_quantity"
    ]

    missing = [
        col for col in feature_columns
        if col not in forecast_df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing forecast features: {missing}. "
            "Regenerate the forecast after updating "
            "forecast_generator.py."
        )

    forecast_df["date"] = pd.to_datetime(
        forecast_df["date"],
        errors="coerce"
    )

    forecast_df = forecast_df.dropna(
        subset=["date"]
    ).copy()

    return model, forecast_df, feature_columns


def explain_selected_prediction(
    selected_date,
    product_id=None,
    store_id=None
):

    model, forecast_df, feature_columns = (
        load_explainability_data()
    )

    selected_date = pd.to_datetime(
        selected_date
    ).date()

    selected_rows = forecast_df[
        forecast_df["date"].dt.date == selected_date
    ].copy()

    if (
        product_id is not None
        and "product_id" in selected_rows.columns
    ):
        selected_rows = selected_rows[
            selected_rows["product_id"].astype(str)
            == str(product_id)
        ]

    if (
        store_id is not None
        and "store_id" in selected_rows.columns
    ):
        selected_rows = selected_rows[
            selected_rows["store_id"].astype(str)
            == str(store_id)
        ]

    if selected_rows.empty:
        raise ValueError(
            "No forecast exists for the selected date, "
            "product and store."
        )

    row = selected_rows.iloc[[0]]

    # Prepare the exact features used during forecasting
    X = row[feature_columns].copy()

    X = X.apply(
        pd.to_numeric,
        errors="coerce"
    )

    if X.isna().any().any():
        raise ValueError(
            "The selected forecast contains missing or "
            "non-numeric model features."
        )

    # Retrieve saved forecast prediction
    predicted_sales = float(
        row["predicted_sales"].iloc[0]
    )

    # Generate SHAP explanation
    explainer = shap.TreeExplainer(model)

    shap_values = explainer.shap_values(X)

    shap_array = np.asarray(shap_values)

    if shap_array.ndim == 3:
        shap_array = shap_array[0, :, 0]
    elif shap_array.ndim == 2:
        shap_array = shap_array[0]

    contributions = shap_array.flatten()

    explanation_df = pd.DataFrame({
        "Feature": feature_columns,
        "Feature_Value": X.iloc[0].values,
        "SHAP_Value": contributions
    })

    explanation_df["Impact"] = np.where(
        explanation_df["SHAP_Value"] > 0,
        "Increases prediction",
        "Decreases prediction"
    )

    explanation_df["Absolute_Impact"] = (
        explanation_df["SHAP_Value"].abs()
    )

    explanation_df = explanation_df.sort_values(
        "Absolute_Impact",
        ascending=False
    ).reset_index(drop=True)

    # Retrieve event information from the forecast
    event_name = "No event recorded"

    if "event_name" in row.columns:

        event_value = row["event_name"].iloc[0]

        if pd.notna(event_value):

            event_value = str(event_value).strip()

            if event_value and event_value.lower() not in [
                "nan",
                "no event"
            ]:
                event_name = event_value

    has_event = int(
        row["has_event"].iloc[0]
    ) if "has_event" in row.columns else 0

    # Find event contribution
    event_rows = explanation_df[
        explanation_df["Feature"] == "has_event"
    ]

    event_contribution = 0.0

    if not event_rows.empty:
        event_contribution = float(
            event_rows["SHAP_Value"].iloc[0]
        )

    if has_event and event_contribution > 0:

        event_interpretation = (
            f"The presence of {event_name} is associated "
            "with an increase in the model prediction."
        )

    elif has_event and event_contribution < 0:

        event_interpretation = (
            f"The presence of {event_name} is associated "
            "with a decrease in the model prediction."
        )

    elif has_event:

        event_interpretation = (
            f"{event_name} is recorded, but its SHAP "
            "contribution is approximately zero."
        )

    else:

        event_interpretation = (
            "No event is recorded for this forecast date."
        )

    return {
        "date": selected_date,
        "actual_sales": None,
        "predicted_sales": predicted_sales,
        "base_value": float(
            np.asarray(
                explainer.expected_value
            ).flatten()[0]
        ),
        "event_name": event_name,
        "has_event": has_event,
        "event_contribution": event_contribution,
        "event_interpretation": event_interpretation,
        "explanation": explanation_df
    }
