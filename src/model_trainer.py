
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from lightgbm import LGBMRegressor


# Input paths from the uploaded-data pipeline
TRAIN_PATH = Path("outputs/forecast_pipeline/train_data.csv")
VALIDATION_PATH = Path("outputs/forecast_pipeline/validation_data.csv")
FEATURE_PATH = Path("outputs/forecast_pipeline/feature_columns.csv")

OUTPUT_DIR = Path("outputs/model_training")
MODEL_DIR = OUTPUT_DIR / "model_artifacts"

TARGET_COLUMN = "sales_quantity"


def calculate_metrics(actual, predicted):
    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))

    total_actual = np.sum(np.abs(actual))

    wape = (
        np.sum(np.abs(actual - predicted)) / total_actual
    ) * 100 if total_actual != 0 else np.nan

    return {
        "MAE": mae,
        "RMSE": rmse,
        "WAPE": wape
    }


def train_and_evaluate():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading training and validation datasets...")

    train_df = pd.read_csv(TRAIN_PATH)
    validation_df = pd.read_csv(VALIDATION_PATH)

    feature_df = pd.read_csv(FEATURE_PATH)

    # Support both feature-column file formats
    if "feature" in feature_df.columns:
        feature_columns = feature_df["feature"].tolist()
    else:
        feature_columns = feature_df.iloc[:, 0].tolist()

    # Remove target from feature list if present
    feature_columns = [
        col for col in feature_columns
        if col != TARGET_COLUMN
    ]

    X_train = train_df[feature_columns]
    y_train = train_df[TARGET_COLUMN]

    X_validation = validation_df[feature_columns]
    y_validation = validation_df[TARGET_COLUMN]

    results = []

    predictions = pd.DataFrame({
        "date": validation_df["date"],
        "actual_sales": y_validation
    })

    for column in ["product_id", "store_id"]:
        if column in validation_df.columns:
            predictions[column] = validation_df[column]

    # 1. Seasonal Naive
    print("\n1. Evaluating Seasonal Naive...")

    start_time = time.time()

    seasonal_predictions = validation_df["lag_7"].to_numpy()
    seasonal_predictions = np.maximum(seasonal_predictions, 0)

    elapsed = time.time() - start_time

    seasonal_metrics = calculate_metrics(
        y_validation.to_numpy(),
        seasonal_predictions
    )

    results.append({
        "Model": "Seasonal Naive",
        **seasonal_metrics,
        "Training_Time_Seconds": elapsed
    })

    predictions["seasonal_naive"] = seasonal_predictions

    # 2. Random Forest
    print("\n2. Training Random Forest...")

    random_forest = RandomForestRegressor(
        n_estimators=100,
        max_depth=12,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=2
    )

    start_time = time.time()
    random_forest.fit(X_train, y_train)
    rf_training_time = time.time() - start_time

    rf_predictions = np.maximum(
        random_forest.predict(X_validation), 0
    )

    rf_metrics = calculate_metrics(
        y_validation.to_numpy(),
        rf_predictions
    )

    results.append({
        "Model": "Random Forest",
        **rf_metrics,
        "Training_Time_Seconds": rf_training_time
    })

    predictions["random_forest"] = rf_predictions

    joblib.dump(
        random_forest,
        MODEL_DIR / "random_forest.pkl"
    )

    # 3. LightGBM
    print("\n3. Training LightGBM...")

    lightgbm_model = LGBMRegressor(
        objective="regression",
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        max_depth=-1,
        random_state=42,
        n_jobs=2,
        verbosity=-1
    )

    start_time = time.time()
    lightgbm_model.fit(X_train, y_train)
    lgbm_training_time = time.time() - start_time

    lgbm_predictions = np.maximum(
        lightgbm_model.predict(X_validation), 0
    )

    lgbm_metrics = calculate_metrics(
        y_validation.to_numpy(),
        lgbm_predictions
    )

    results.append({
        "Model": "LightGBM",
        **lgbm_metrics,
        "Training_Time_Seconds": lgbm_training_time
    })

    predictions["lightgbm"] = lgbm_predictions

    joblib.dump(
        lightgbm_model,
        MODEL_DIR / "lightgbm.pkl"
    )

    # Save model comparison
    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        "WAPE", ascending=True
    ).reset_index(drop=True)

    results_df.to_csv(
        OUTPUT_DIR / "model_comparison.csv",
        index=False
    )

    predictions.to_csv(
        OUTPUT_DIR / "validation_predictions.csv",
        index=False
    )

    # Select best model
    best_model = results_df.iloc[0]["Model"]

    with open(OUTPUT_DIR / "best_model.txt", "w") as file:
        file.write(
            f"Best model based on validation WAPE: {best_model}\n"
        )
        file.write(results_df.iloc[0].to_string())

    print("\nMODEL EVALUATION RESULTS")
    print(results_df.to_string(index=False))

    print(f"\nBest model based on WAPE: {best_model}")

    print(f"\nResults saved in: {OUTPUT_DIR}")

    return {
        "results": results_df,
        "best_model": best_model,
        "predictions": predictions
    }


if __name__ == "__main__":
    train_and_evaluate()
