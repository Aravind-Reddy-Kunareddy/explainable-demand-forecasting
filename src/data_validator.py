
import numpy as np
import pandas as pd


# --------------------------------------------------
# DATE PARSING
# --------------------------------------------------

def _parse_dates(date_series):
    """
    Supports common retail date formats:
    DD-MM-YYYY, YYYY-MM-DD, DD/MM/YYYY,
    MM/DD/YYYY and other recognizable formats.

    Ambiguous dates are interpreted as day-first.
    """

    values = date_series.astype("string").str.strip()

    dates = pd.Series(
        pd.NaT,
        index=date_series.index,
        dtype="datetime64[ns]"
    )

    # Try common unambiguous formats first
    date_formats = [
        "%Y-%m-%d",
        "%Y-%m-%d %H:%M:%S",
        "%d-%m-%Y",
        "%d/%m/%Y",
        "%d-%m-%Y %H:%M:%S",
        "%d/%m/%Y %H:%M:%S",
        "%Y/%m/%d",
        "%Y%m%d"
    ]

    for date_format in date_formats:

        missing_mask = dates.isna()

        if not missing_mask.any():
            break

        parsed = pd.to_datetime(
            values[missing_mask],
            format=date_format,
            errors="coerce"
        )

        dates.loc[missing_mask] = parsed

    # Fallback for remaining recognizable formats
    missing_mask = dates.isna()

    if missing_mask.any():

        parsed = pd.to_datetime(
            values[missing_mask],
            dayfirst=True,
            errors="coerce"
        )

        dates.loc[missing_mask] = parsed

    return dates


# --------------------------------------------------
# DATASET VALIDATION
# --------------------------------------------------

def validate_dataset(
    uploaded_df,
    column_mapping,
    min_history_days=180
):

    if uploaded_df is None or uploaded_df.empty:
        raise ValueError("Uploaded dataset is empty.")

    df = uploaded_df.copy()

    # --------------------------------------------------
    # 1. APPLY COLUMN MAPPING SAFELY
    # --------------------------------------------------

    if column_mapping is None:
        column_mapping = {}

    # Accept original column names OR standardized names
    required_columns = ["date", "sales_quantity"]

    for standard_name in required_columns:

        original_name = column_mapping.get(standard_name)

        if standard_name in df.columns:
            continue

        if not original_name:
            raise ValueError(
                f"Column mapping missing for '{standard_name}'."
            )

        if original_name not in df.columns:
            raise ValueError(
                f"Neither mapped column '{original_name}' "
                f"nor standardized column '{standard_name}' exists."
            )

    # Rename only columns that have not already been standardized
    rename_mapping = {}

    for standard_name, original_name in column_mapping.items():

        if not original_name:
            continue

        if (
            original_name in df.columns
            and standard_name not in df.columns
        ):
            rename_mapping[original_name] = standard_name

    df = df.rename(columns=rename_mapping)

    # --------------------------------------------------
    # 2. CHECK REQUIRED COLUMNS
    # --------------------------------------------------

    for column in required_columns:

        if column not in df.columns:
            raise ValueError(
                f"Required column '{column}' is missing."
            )

    # --------------------------------------------------
    # 3. PARSE DATES
    # --------------------------------------------------

    df["date"] = _parse_dates(df["date"])

    invalid_dates = int(df["date"].isna().sum())

    valid_date_df = df[
        df["date"].notna()
    ].copy()

    if valid_date_df.empty:
        raise ValueError(
            "No valid dates found. Please check the date column."
        )

    # --------------------------------------------------
    # 4. VALIDATE SALES VALUES
    # --------------------------------------------------

    df["sales_quantity"] = pd.to_numeric(
        df["sales_quantity"],
        errors="coerce"
    )

    missing_sales = int(
        df["sales_quantity"].isna().sum()
    )

    sales_values = df["sales_quantity"].dropna()

    infinite_sales = int(
        np.isinf(sales_values).sum()
    )

    negative_sales = int(
        (sales_values < 0).sum()
    )

    # --------------------------------------------------
    # 5. CHECK HISTORICAL COVERAGE
    # --------------------------------------------------

    unique_dates = int(
        valid_date_df["date"].nunique()
    )

    first_date = valid_date_df["date"].min()
    last_date = valid_date_df["date"].max()

    history_days = (
        last_date - first_date
    ).days + 1

    sufficient_history = (
        history_days >= min_history_days
    )

    # --------------------------------------------------
    # 6. CHECK DUPLICATE RECORDS
    # --------------------------------------------------

    duplicate_check_columns = ["date"]

    for column in ["product_id", "store_id"]:

        if column in valid_date_df.columns:
            duplicate_check_columns.append(column)

    duplicate_rows = int(
        valid_date_df.duplicated(
            subset=duplicate_check_columns,
            keep="first"
        ).sum()
    )

    # --------------------------------------------------
    # 7. CHECK MISSING CALENDAR DATES
    # --------------------------------------------------

    complete_calendar = pd.date_range(
        start=first_date,
        end=last_date,
        freq="D"
    )

    observed_dates = pd.DatetimeIndex(
        valid_date_df["date"].drop_duplicates()
    )

    missing_calendar_dates = len(
        complete_calendar.difference(observed_dates)
    )

    # --------------------------------------------------
    # 8. FINAL VALIDATION
    # --------------------------------------------------

    forecasting_ready = all([
        sufficient_history,
        invalid_dates == 0,
        missing_sales == 0,
        infinite_sales == 0,
        negative_sales == 0,
        duplicate_rows == 0
    ])

    validation_report = {
        "total_rows": len(df),
        "unique_dates": unique_dates,
        "first_date": first_date,
        "last_date": last_date,
        "history_days": history_days,
        "minimum_required_days": min_history_days,
        "sufficient_history": sufficient_history,
        "invalid_dates": invalid_dates,
        "missing_sales": missing_sales,
        "infinite_sales": infinite_sales,
        "negative_sales": negative_sales,
        "duplicate_rows": duplicate_rows,
        "missing_calendar_dates": missing_calendar_dates,
        "duplicate_check_columns": duplicate_check_columns,
        "forecasting_ready": forecasting_ready
    }

    # --------------------------------------------------
    # 9. PRINT VALIDATION REPORT
    # --------------------------------------------------

    print("\nDATASET VALIDATION REPORT")

    for key, value in validation_report.items():
        print(f"{key}: {value}")

    return df, validation_report
