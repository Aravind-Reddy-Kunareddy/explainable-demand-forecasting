
import numpy as np
import pandas as pd


REQUIRED_COLUMNS = ["date", "sales_quantity"]

OPTIONAL_COLUMNS = [
    "product_id",
    "store_id",
    "price",
    "event",
    "category"
]


def preprocess_dataset(df, column_mapping):
    """
    Dynamically preprocess retail forecasting datasets.

    Supports:
    - Original uploaded column names
    - Already standardized column names
    - Optional product, store, price, event and category columns

    Returns:
        cleaned_df, preprocessing_report
    """

    if df is None or df.empty:
        raise ValueError("The input dataset is empty.")

    data = df.copy()

    if column_mapping is None:
        column_mapping = {}

    # --------------------------------------------------
    # 1. VALIDATE REQUIRED COLUMNS
    # --------------------------------------------------

    for role in REQUIRED_COLUMNS:

        source_column = column_mapping.get(role)

        # Accept already-standardized columns
        if role in data.columns:
            continue

        if source_column is None:
            raise ValueError(
                f"Required column mapping is missing: {role}"
            )

        if source_column not in data.columns:
            raise ValueError(
                f"Neither mapped column '{source_column}' "
                f"nor standardized column '{role}' exists."
            )

    # --------------------------------------------------
    # 2. RENAME COLUMNS SAFELY
    # --------------------------------------------------

    rename_mapping = {}

    for role in REQUIRED_COLUMNS + OPTIONAL_COLUMNS:

        source_column = column_mapping.get(role)

        if source_column is None:
            continue

        # Rename only if the standardized name does not exist
        if (
            source_column in data.columns
            and role not in data.columns
            and source_column != role
        ):
            rename_mapping[source_column] = role

    data = data.rename(columns=rename_mapping)

    # Final required-column check
    for column in REQUIRED_COLUMNS:

        if column not in data.columns:
            raise ValueError(
                f"Required standardized column '{column}' "
                f"is missing after mapping."
            )

    # --------------------------------------------------
    # 3. INITIAL REPORT
    # --------------------------------------------------

    report = {
        "rows_before_preprocessing": len(data),
        "columns_before_preprocessing": len(data.columns),
        "column_mapping_applied": rename_mapping
    }

    # --------------------------------------------------
    # 4. CONVERT DATE COLUMN
    # --------------------------------------------------

    original_dates = data["date"].copy()

    data["date"] = pd.to_datetime(
        data["date"],
        errors="coerce",
        dayfirst=True
    )

    report["invalid_dates"] = int(
        data["date"].isna().sum()
    )

    # --------------------------------------------------
    # 5. CONVERT SALES QUANTITY
    # --------------------------------------------------

    original_sales = data["sales_quantity"].copy()

    data["sales_quantity"] = pd.to_numeric(
        data["sales_quantity"],
        errors="coerce"
    )

    report["missing_sales"] = int(
        original_sales.isna().sum()
    )

    report["non_numeric_sales"] = int(
        (
            original_sales.notna()
            & data["sales_quantity"].isna()
        ).sum()
    )

    # --------------------------------------------------
    # 6. HANDLE INFINITE SALES
    # --------------------------------------------------

    sales_values = data["sales_quantity"].to_numpy(
        dtype=float,
        na_value=np.nan
    )

    infinite_sales = np.isinf(sales_values)

    report["infinite_sales"] = int(
        infinite_sales.sum()
    )

    data.loc[
        infinite_sales,
        "sales_quantity"
    ] = np.nan

    # --------------------------------------------------
    # 7. CHECK NEGATIVE SALES
    # --------------------------------------------------

    report["negative_sales"] = int(
        (data["sales_quantity"] < 0).sum()
    )

    # --------------------------------------------------
    # 8. CONVERT OPTIONAL PRICE COLUMN
    # --------------------------------------------------

    if "price" in data.columns:

        data["price"] = pd.to_numeric(
            data["price"],
            errors="coerce"
        )

        report["missing_prices"] = int(
            data["price"].isna().sum()
        )

    else:

        report["missing_prices"] = (
            "Price column not available"
        )

    # --------------------------------------------------
    # 9. CHECK OPTIONAL COLUMN MISSING VALUES
    # --------------------------------------------------

    optional_missing = {}

    for column in OPTIONAL_COLUMNS:

        if column in data.columns:

            optional_missing[column] = int(
                data[column].isna().sum()
            )

    report["optional_column_missing_values"] = (
        optional_missing
    )

    # --------------------------------------------------
    # 10. REMOVE INVALID REQUIRED RECORDS
    # --------------------------------------------------

    invalid_required = (
        data["date"].isna()
        | data["sales_quantity"].isna()
    )

    report["rows_removed_invalid_required_values"] = (
        int(invalid_required.sum())
    )

    data = data.loc[
        ~invalid_required
    ].copy()

    # --------------------------------------------------
    # 11. REMOVE EXACT DUPLICATES
    # --------------------------------------------------

    duplicates = int(
        data.duplicated().sum()
    )

    report["exact_duplicate_rows"] = duplicates

    data = data.drop_duplicates().copy()

    # --------------------------------------------------
    # 12. SORT DATA
    # --------------------------------------------------

    sort_columns = ["date"]

    for column in ["product_id", "store_id"]:

        if column in data.columns:
            sort_columns.append(column)

    data = data.sort_values(
        sort_columns
    ).reset_index(drop=True)

    # --------------------------------------------------
    # 13. FINAL REPORT
    # --------------------------------------------------

    report["rows_after_preprocessing"] = len(data)

    report["columns_after_preprocessing"] = len(
        data.columns
    )

    report["preprocessing_successful"] = (
        not data.empty
    )

    print("\nPREPROCESSING REPORT")

    for key, value in report.items():
        print(f"{key}: {value}")

    return data, report
