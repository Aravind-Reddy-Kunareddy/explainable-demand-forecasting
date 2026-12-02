
from pathlib import Path

import pandas as pd


INPUT_PATH = Path("outputs/m5_sample_long.csv")
OUTPUT_DIR = Path("outputs/forecast_data_preparation")

DATE_COLUMN = "date"
TARGET_COLUMN = "sales_quantity"

LAG_PERIODS = [7, 14, 28]
ROLLING_WINDOWS = [7, 28]


def prepare_forecasting_data(
    input_path=INPUT_PATH,
    output_dir=OUTPUT_DIR,
    train_ratio=0.80
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading integrated dataset...")
    df = pd.read_csv(input_path)

    required_columns = [DATE_COLUMN, TARGET_COLUMN]
    missing = [col for col in required_columns if col not in df.columns]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df[DATE_COLUMN] = pd.to_datetime(df[DATE_COLUMN], errors="coerce")
    df[TARGET_COLUMN] = pd.to_numeric(
        df[TARGET_COLUMN], errors="coerce"
    )

    df = df.dropna(subset=required_columns)
    df = df.sort_values(DATE_COLUMN).copy()

    # Group by product and store when those columns are available.
    group_columns = [
        col for col in ["product_id", "store_id"]
        if col in df.columns
    ]

    sort_columns = group_columns + [DATE_COLUMN]
    df = df.sort_values(sort_columns).reset_index(drop=True)

    # Calendar features.
    df["day"] = df[DATE_COLUMN].dt.day
    df["month"] = df[DATE_COLUMN].dt.month
    df["year"] = df[DATE_COLUMN].dt.year
    df["day_of_week"] = df[DATE_COLUMN].dt.dayofweek
    df["week_of_year"] = (
        df[DATE_COLUMN].dt.isocalendar().week.astype(int)
    )
    df["is_weekend"] = (
        df["day_of_week"] >= 5
    ).astype(int)

    # Lag and rolling features use only previous observations.
    if group_columns:
        grouped_sales = df.groupby(
            group_columns, sort=False
        )[TARGET_COLUMN]

        for lag in LAG_PERIODS:
            df[f"lag_{lag}"] = grouped_sales.shift(lag)

        for window in ROLLING_WINDOWS:
            df[f"rolling_mean_{window}"] = grouped_sales.transform(
                lambda s: s.shift(1).rolling(
                    window=window, min_periods=window
                ).mean()
            )

            df[f"rolling_std_{window}"] = grouped_sales.transform(
                lambda s: s.shift(1).rolling(
                    window=window, min_periods=window
                ).std()
            )
    else:
        for lag in LAG_PERIODS:
            df[f"lag_{lag}"] = df[TARGET_COLUMN].shift(lag)

        for window in ROLLING_WINDOWS:
            previous_sales = df[TARGET_COLUMN].shift(1)

            df[f"rolling_mean_{window}"] = (
                previous_sales.rolling(
                    window=window, min_periods=window
                ).mean()
            )

            df[f"rolling_std_{window}"] = (
                previous_sales.rolling(
                    window=window, min_periods=window
                ).std()
            )

    feature_columns = [
        "day", "month", "year", "day_of_week",
        "week_of_year", "is_weekend",
        "lag_7", "lag_14", "lag_28",
        "rolling_mean_7", "rolling_std_7",
        "rolling_mean_28", "rolling_std_28"
    ]

    # Remove rows without the history needed for all features.
    before = len(df)
    model_data = df.dropna(
        subset=feature_columns + [TARGET_COLUMN]
    ).copy()

    model_data = model_data.sort_values(
        DATE_COLUMN
    ).reset_index(drop=True)

    # Split using unique dates, not random rows.
    unique_dates = sorted(model_data[DATE_COLUMN].unique())

    if len(unique_dates) < 2:
        raise ValueError("Not enough dates to create a train-validation split.")

    split_index = int(len(unique_dates) * train_ratio)
    split_index = max(1, min(split_index, len(unique_dates) - 1))

    cutoff_date = unique_dates[split_index]

    train_data = model_data[
        model_data[DATE_COLUMN] < cutoff_date
    ].copy()

    validation_data = model_data[
        model_data[DATE_COLUMN] >= cutoff_date
    ].copy()

    if train_data.empty or validation_data.empty:
        raise ValueError("Train or validation dataset is empty.")

    # Save datasets and metadata.
    train_data.to_csv(
        output_dir / "train_data.csv", index=False
    )

    validation_data.to_csv(
        output_dir / "validation_data.csv", index=False
    )

    pd.Series(feature_columns, name="feature").to_csv(
        output_dir / "feature_columns.csv", index=False
    )

    summary = {
        "original_records": len(df),
        "model_ready_records": len(model_data),
        "records_removed_for_missing_features": before - len(model_data),
        "unique_dates": len(unique_dates),
        "training_records": len(train_data),
        "validation_records": len(validation_data),
        "training_start": str(train_data[DATE_COLUMN].min().date()),
        "training_end": str(train_data[DATE_COLUMN].max().date()),
        "validation_start": str(validation_data[DATE_COLUMN].min().date()),
        "validation_end": str(validation_data[DATE_COLUMN].max().date()),
        "cutoff_date": str(pd.Timestamp(cutoff_date).date()),
        "training_percentage": round(
            len(train_data) / len(model_data) * 100, 2
        ),
        "validation_percentage": round(
            len(validation_data) / len(model_data) * 100, 2
        ),
        "grouping_columns": group_columns,
        "features_used": feature_columns,
        "target_column": TARGET_COLUMN
    }

    with open(output_dir / "preparation_summary.txt", "w") as file:
        for key, value in summary.items():
            file.write(f"{key}: {value}\n")

    print("\nFORECASTING DATA PREPARATION SUCCESSFUL")
    for key, value in summary.items():
        print(f"{key}: {value}")

    print(f"\nAll results saved in: {output_dir}")


if __name__ == "__main__":
    prepare_forecasting_data()
