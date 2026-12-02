
from pathlib import Path
import time
import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from lightgbm import LGBMRegressor


def calculate_metrics(actual, predicted):
    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))

    denominator = np.sum(np.abs(actual))

    wape = (
        np.sum(np.abs(actual - predicted)) / denominator * 100
        if denominator != 0
        else np.nan
    )

    return {
        "MAE": mae,
        "RMSE": rmse,
        "WAPE": wape
    }


def train_uploaded_models(
    train_data,
    validation_data,
    feature_columns,
    target_column="sales_quantity",
    output_dir="outputs/generic_model_training"
):
    output_path = Path(output_dir)
    model_dir = output_path / "model_artifacts"

    model_dir.mkdir(parents=True, exist_ok=True)

    X_train = train_data[feature_columns].copy()
    y_train = train_data[target_column].copy()

    X_validation = validation_data[feature_columns].copy()
    y_validation = validation_data[target_column].copy()

    results = []
    predictions = validation_data[
        [column for column in
         ["date", "product_id", "store_id", target_column]
         if column in validation_data.columns]
    ].copy()

    trained_models = {}

    # 1. Seasonal Naive
    start_time = time.time()

    seasonal_predictions = validation_data["lag_7"].to_numpy()

    seasonal_time = time.time() - start_time

    predictions["Seasonal Naive"] = seasonal_predictions

    seasonal_metrics = calculate_metrics(
        y_validation.to_numpy(),
        seasonal_predictions
    )

    results.append({
        "Model": "Seasonal Naive",
        **seasonal_metrics,
        "Training_Time_Seconds": seasonal_time
    })

    # 2. Random Forest
    random_forest = RandomForestRegressor(
        n_estimators=100,
        max_depth=15,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=2
    )

    start_time = time.time()
    random_forest.fit(X_train, y_train)
    rf_time = time.time() - start_time

    rf_predictions = random_forest.predict(X_validation)
    rf_predictions = np.maximum(rf_predictions, 0)

    predictions["Random Forest"] = rf_predictions

    rf_metrics = calculate_metrics(
        y_validation.to_numpy(),
        rf_predictions
    )

    results.append({
        "Model": "Random Forest",
        **rf_metrics,
        "Training_Time_Seconds": rf_time
    })

    trained_models["Random Forest"] = random_forest

    joblib.dump(
        random_forest,
        model_dir / "random_forest.pkl"
    )

    # 3. LightGBM
    lightgbm_model = LGBMRegressor(
        n_estimators=100,
        learning_rate=0.05,
        num_leaves=31,
        max_depth=-1,
        random_state=42,
        n_jobs=2,
        verbosity=-1
    )

    start_time = time.time()
    lightgbm_model.fit(X_train, y_train)
    lgbm_time = time.time() - start_time

    lgbm_predictions = lightgbm_model.predict(X_validation)
    lgbm_predictions = np.maximum(lgbm_predictions, 0)

    predictions["LightGBM"] = lgbm_predictions

    lgbm_metrics = calculate_metrics(
        y_validation.to_numpy(),
        lgbm_predictions
    )

    results.append({
        "Model": "LightGBM",
        **lgbm_metrics,
        "Training_Time_Seconds": lgbm_time
    })

    trained_models["LightGBM"] = lightgbm_model

    joblib.dump(
        lightgbm_model,
        model_dir / "lightgbm.pkl"
    )

    # Compare models
    comparison = pd.DataFrame(results)
    comparison = comparison.sort_values(
        by="WAPE",
        ascending=True
    ).reset_index(drop=True)

    best_model = comparison.iloc[0]["Model"]

    # Save outputs
    comparison.to_csv(
        output_path / "model_comparison.csv",
        index=False
    )

    predictions.to_csv(
        output_path / "validation_predictions.csv",
        index=False
    )

    pd.Series(feature_columns).to_csv(
        output_path / "feature_columns.csv",
        index=False,
        header=["feature"]
    )

    with open(output_path / "best_model.txt", "w") as file:
        file.write(f"Best model based on WAPE: {best_model}")

    return {
        "comparison": comparison,
        "predictions": predictions,
        "trained_models": trained_models,
        "best_model": best_model
    }
