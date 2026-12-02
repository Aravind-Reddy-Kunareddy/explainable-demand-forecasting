
import pandas as pd


def create_features(
    df,
    date_column="date",
    target_column="sales_quantity",
    group_columns=None
):
    """
    Create calendar, lag and rolling features.
    Historical features use only past observations.
    """

    if df is None or df.empty:
        raise ValueError("Input dataset is empty.")

    data = df.copy()

    # Validate required columns
    for column in [date_column, target_column]:
        if column not in data.columns:
            raise ValueError(
                f"Required column '{column}' not found."
            )

    data[date_column] = pd.to_datetime(
        data[date_column], errors="coerce"
    )

    data[target_column] = pd.to_numeric(
        data[target_column], errors="coerce"
    )

    data = data.dropna(
        subset=[date_column, target_column]
    ).copy()

    # Automatically use available product/store columns
    if group_columns is None:
        group_columns = [
            col for col in ["product_id", "store_id"]
            if col in data.columns
        ]

    # Validate grouping columns
    for column in group_columns:
        if column not in data.columns:
            raise ValueError(
                f"Grouping column '{column}' not found."
            )

    # Sort data before calculating historical features
    sort_columns = group_columns + [date_column]

    data = data.sort_values(
        sort_columns
    ).reset_index(drop=True)

    # Calendar features
    data["day"] = data[date_column].dt.day
    data["month"] = data[date_column].dt.month
    data["year"] = data[date_column].dt.year
    data["day_of_week"] = data[date_column].dt.dayofweek

    data["week_of_year"] = (
        data[date_column].dt.isocalendar().week.astype(int)
    )

    data["is_weekend"] = (
        data["day_of_week"] >= 5
    ).astype(int)

    # Calculate lag and rolling features
    if group_columns:

        grouped = data.groupby(
            group_columns, sort=False
        )[target_column]

        for lag in [7, 14, 28]:
            data[f"lag_{lag}"] = grouped.shift(lag)

        for window in [7, 28]:

            data[f"rolling_mean_{window}"] = grouped.transform(
                lambda series: (
                    series.shift(1)
                    .rolling(
                        window=window,
                        min_periods=window
                    )
                    .mean()
                )
            )

            data[f"rolling_std_{window}"] = grouped.transform(
                lambda series: (
                    series.shift(1)
                    .rolling(
                        window=window,
                        min_periods=window
                    )
                    .std()
                )
            )

    else:

        historical_sales = data[target_column]

        for lag in [7, 14, 28]:
            data[f"lag_{lag}"] = (
                historical_sales.shift(lag)
            )

        for window in [7, 28]:

            previous_sales = historical_sales.shift(1)

            data[f"rolling_mean_{window}"] = (
                previous_sales.rolling(
                    window=window,
                    min_periods=window
                ).mean()
            )

            data[f"rolling_std_{window}"] = (
                previous_sales.rolling(
                    window=window,
                    min_periods=window
                ).std()
            )

    # Feature engineering report
    engineered_features = [
        "day", "month", "year",
        "day_of_week", "week_of_year", "is_weekend",
        "lag_7", "lag_14", "lag_28",
        "rolling_mean_7", "rolling_std_7",
        "rolling_mean_28", "rolling_std_28"
    ]

    report = {
        "rows_processed": len(data),
        "grouping_columns": group_columns,
        "features_created": engineered_features,
        "total_features_created": len(engineered_features),
        "missing_feature_values": int(
            data[engineered_features].isna().sum().sum()
        )
    }

    return data, report
