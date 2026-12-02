
import numpy as np
import pandas as pd


def validate_features(
    df,
    target_column="sales_quantity",
    feature_columns=None,
    group_columns=None
):
    """
    Validate engineered features and create a model-ready dataset.
    The original input DataFrame is not modified.
    """

    if df is None or df.empty:
        raise ValueError("Input dataset is empty.")

    if target_column not in df.columns:
        raise ValueError(
            f"Target column '{target_column}' not found."
        )

    if feature_columns is None:
        feature_columns = [
            "day", "month", "year",
            "day_of_week", "week_of_year", "is_weekend",
            "lag_7", "lag_14", "lag_28",
            "rolling_mean_7", "rolling_std_7",
            "rolling_mean_28", "rolling_std_28"
        ]

    missing_columns = [
        col for col in feature_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Feature columns not found: {missing_columns}"
        )

    data = df.copy()

    # Check feature data types
    non_numeric = [
        col for col in feature_columns
        if not pd.api.types.is_numeric_dtype(data[col])
    ]

    if non_numeric:
        raise ValueError(
            f"Non-numeric features found: {non_numeric}"
        )

    # Check missing values
    missing_values = data[feature_columns].isna().sum()

    # Check infinite values
    infinite_values = {}

    for col in feature_columns:
        values = pd.to_numeric(
            data[col], errors="coerce"
        ).to_numpy(dtype=float, na_value=np.nan)

        infinite_values[col] = int(
            np.isinf(values).sum()
        )

    # Check constant features
    constant_features = [
        col for col in feature_columns
        if data[col].nunique(dropna=True) <= 1
    ]

    # Check duplicate records
    duplicate_rows = int(data.duplicated().sum())

    # Prepare a separate model-ready dataset
    model_data = data.replace(
        [np.inf, -np.inf], np.nan
    )

    model_data = model_data.dropna(
        subset=feature_columns + [target_column]
    ).copy()

    # Check duplicate date/group combinations
    duplicate_key_rows = None

    if group_columns is not None:
        keys = group_columns + ["date"]

        if all(col in data.columns for col in keys):
            duplicate_key_rows = int(
                data.duplicated(subset=keys).sum()
            )

    report = {
        "total_rows": len(data),
        "total_features_checked": len(feature_columns),
        "missing_values_per_feature": missing_values.to_dict(),
        "total_missing_feature_values": int(
            missing_values.sum()
        ),
        "infinite_values_per_feature": infinite_values,
        "total_infinite_values": sum(
            infinite_values.values()
        ),
        "constant_features": constant_features,
        "duplicate_rows": duplicate_rows,
        "duplicate_date_group_rows": duplicate_key_rows,
        "model_ready_rows": len(model_data),
        "rows_removed_for_missing_or_infinite_values": (
            len(data) - len(model_data)
        ),
        "feature_validation_successful": (
            len(model_data) > 0
        )
    }

    return model_data, report
