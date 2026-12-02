
from pathlib import Path

import pandas as pd

from src.data_validator import validate_dataset
from src.preprocessor import preprocess_dataset
from src.feature_engineer import create_features
from src.feature_validator import validate_features


OUTPUT_DIR = Path("outputs/forecast_pipeline")

FEATURE_COLUMNS = [
    "day", "month", "year",
    "day_of_week", "week_of_year", "is_weekend",
    "lag_7", "lag_14", "lag_28",
    "rolling_mean_7", "rolling_std_7",
    "rolling_mean_28", "rolling_std_28"
]


def aggregate_daily_sales(df):
    """
    Convert transaction-level data into daily sales records.
    Preserve event names and category information.
    """

    group_columns = [
        col for col in ["product_id", "store_id"]
        if col in df.columns
    ]

    aggregation = {
        "sales_quantity": "sum"
    }

    if "price" in df.columns:
        aggregation["price"] = "mean"

    # Preserve event and category information
    for column in ["event", "event_name", "event_name_1",
                   "holiday", "festival", "special_event",
                   "category"]:

        if column in df.columns:
            aggregation[column] = (
                lambda values: ", ".join(
                    sorted(
                        values.dropna().astype(str).unique()
                    )
                ) if values.notna().any() else None
            )

    daily = (
        df.groupby(
            ["date"] + group_columns,
            as_index=False,
            dropna=False
        )
        .agg(aggregation)
    )

    # Ensure each product/store has a daily time series
    regularized_groups = []

    if group_columns:

        grouped = daily.groupby(
            group_columns,
            dropna=False,
            sort=False
        )

        for key, group in grouped:

            if not isinstance(key, tuple):
                key = (key,)

            group_info = dict(zip(group_columns, key))

            group = group.sort_values("date").set_index("date")

            date_range = pd.date_range(
                group.index.min(),
                group.index.max(),
                freq="D"
            )

            group = group.reindex(date_range)
            group.index.name = "date"

            group["sales_quantity"] = (
                group["sales_quantity"].fillna(0)
            )

            group = group.reset_index()

            for column, value in group_info.items():
                group[column] = value

            regularized_groups.append(group)

    else:

        daily = daily.sort_values("date").set_index("date")

        date_range = pd.date_range(
            daily.index.min(),
            daily.index.max(),
            freq="D"
        )

        daily = daily.reindex(date_range)
        daily.index.name = "date"

        daily["sales_quantity"] = (
            daily["sales_quantity"].fillna(0)
        )

        daily = daily.reset_index()
        regularized_groups = [daily]

    result = pd.concat(
        regularized_groups,
        ignore_index=True
    )

    result = result.sort_values(
        group_columns + ["date"]
    ).reset_index(drop=True)

    return result, group_columns


def prepare_uploaded_dataset(
    uploaded_df,
    column_mapping,
    min_history_days=180,
    train_ratio=0.80,
    output_dir=OUTPUT_DIR
):
    """
    Prepare uploaded business data for demand forecasting.
    Uses one generic event feature: has_event.
    """

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("1. Validating uploaded dataset...")

    validated_df, validation_report = validate_dataset(
        uploaded_df,
        column_mapping,
        min_history_days=min_history_days
    )

    if not validation_report["forecasting_ready"]:
        raise ValueError(
            "Dataset is not ready for forecasting. "
            f"Validation report: {validation_report}"
        )

    print("2. Preprocessing dataset...")

    cleaned_df, preprocessing_report = preprocess_dataset(
        validated_df,
        column_mapping
    )

    if cleaned_df.empty:
        raise ValueError(
            "No usable records remain after preprocessing."
        )

    print("3. Aggregating daily sales...")

    daily_df, group_columns = aggregate_daily_sales(
        cleaned_df
    )

    print("4. Generating forecasting features...")

    featured_df, feature_report = create_features(
        daily_df,
        group_columns=group_columns
    )

    # Add the generic event feature only when event data exists
    model_feature_columns = FEATURE_COLUMNS.copy()

    event_features = feature_report.get(
        "event_features_created", []
    )

    model_feature_columns.extend(event_features)

    print("Event column detected:",
          feature_report.get("event_column_detected"))

    print("Event features detected:", event_features)
    print("Total model features:", len(model_feature_columns))

    print("5. Validating forecasting features...")

    model_df, feature_validation_report = validate_features(
        featured_df,
        feature_columns=model_feature_columns,
        group_columns=group_columns
    )

    if model_df.empty:
        raise ValueError(
            "No model-ready records available after feature validation."
        )

    # Chronological split
    unique_dates = sorted(model_df["date"].unique())

    if len(unique_dates) < 2:
        raise ValueError(
            "Not enough model-ready dates for train-validation split."
        )

    split_index = int(len(unique_dates) * train_ratio)

    split_index = max(
        1,
        min(split_index, len(unique_dates) - 1)
    )

    cutoff_date = unique_dates[split_index]

    train_df = model_df[
        model_df["date"] < cutoff_date
    ].copy()

    validation_df = model_df[
        model_df["date"] >= cutoff_date
    ].copy()

    if train_df.empty or validation_df.empty:
        raise ValueError(
            "Training or validation data is empty."
        )

    # Save prepared datasets
    daily_df.to_csv(
        output_dir / "daily_sales.csv",
        index=False
    )

    featured_df.to_csv(
        output_dir / "featured_data.csv",
        index=False
    )

    train_df.to_csv(
        output_dir / "train_data.csv",
        index=False
    )

    validation_df.to_csv(
        output_dir / "validation_data.csv",
        index=False
    )

    pd.Series(
        model_feature_columns,
        name="feature"
    ).to_csv(
        output_dir / "feature_columns.csv",
        index=False
    )

    summary = {
        "uploaded_records": len(uploaded_df),
        "cleaned_records": len(cleaned_df),
        "daily_records": len(daily_df),
        "model_ready_records": len(model_df),
        "training_records": len(train_df),
        "validation_records": len(validation_df),
        "training_start": str(
            train_df["date"].min().date()
        ),
        "training_end": str(
            train_df["date"].max().date()
        ),
        "validation_start": str(
            validation_df["date"].min().date()
        ),
        "validation_end": str(
            validation_df["date"].max().date()
        ),
        "cutoff_date": str(
            pd.Timestamp(cutoff_date).date()
        ),
        "grouping_columns": group_columns,
        "event_column": feature_report.get(
            "event_column_detected"
        ),
        "event_features": event_features,
        "features_used": model_feature_columns
    }

    with open(
        output_dir / "pipeline_summary.txt",
        "w",
        encoding="utf-8"
    ) as file:

        for key, value in summary.items():
            file.write(f"{key}: {value}\n")

    print("\nGENERIC FORECASTING PIPELINE COMPLETED")

    for key, value in summary.items():
        print(f"{key}: {value}")

    print(f"\nResults saved in: {output_dir}")

    return {
        "daily_data": daily_df,
        "featured_data": featured_df,
        "train_data": train_df,
        "validation_data": validation_df,
        "feature_columns": model_feature_columns,
        "group_columns": group_columns,
        "validation_report": validation_report,
        "preprocessing_report": preprocessing_report,
        "feature_report": feature_report,
        "feature_validation_report": feature_validation_report,
        "summary": summary
    }
