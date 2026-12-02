
import re
import pandas as pd


# Common column names used by retail businesses
COLUMN_ALIASES = {
    "date": [
        "date", "order_date", "sales_date", "transaction_date",
        "timestamp", "datetime", "day"
    ],

    "sales_quantity": [
        "sales", "quantity", "qty", "units_sold",
        "sales_quantity", "demand", "units", "volume",
        "total_quantity", "units_dispatched"
    ],

    "product_id": [
        "product_id", "item_id", "product", "item",
        "sku", "sku_id", "product_code", "item_code"
    ],

    "store_id": [
        "store_id", "store", "shop_id", "outlet_id",
        "branch_id", "location_id", "branch_name"
    ],

    "price": [
        "price", "sell_price", "selling_price",
        "unit_price", "product_price"
    ],

    "event": [
        "event", "event_name", "event_name_1",
        "holiday", "festival", "special_event"
    ],

    "category": [
        "category", "cat_id", "product_category",
        "department", "dept_id"
    ]
}


def normalize_column_name(column):
    """Normalize column names for comparison."""

    return re.sub(
        r"[^a-z0-9]+",
        "_",
        str(column).strip().lower()
    ).strip("_")


def detect_columns(df):
    """
    Automatically identify possible retail forecasting columns.
    Returns detected columns, alternatives and confidence levels.
    """

    detected = {}
    candidates = {}
    confidence = {}

    normalized_columns = {
        normalize_column_name(col): col
        for col in df.columns
    }

    for role, aliases in COLUMN_ALIASES.items():

        matches = []

        for alias in aliases:
            if alias in normalized_columns:
                original_column = normalized_columns[alias]
                matches.append(original_column)

        candidates[role] = matches

        if matches:
            detected[role] = matches[0]
            confidence[role] = (
                "High" if len(matches) == 1 else "Review"
            )
        else:
            detected[role] = None
            confidence[role] = "Not detected"

    # Additional date detection using data types
    if detected["date"] is None:

        for column in df.columns:
            if pd.api.types.is_datetime64_any_dtype(df[column]):
                detected["date"] = column
                candidates["date"].append(column)
                confidence["date"] = "High"
                break

    # Detect M5-style wide-format daily sales columns
    wide_sales_columns = [
        col for col in df.columns
        if re.fullmatch(r"d_\d+", str(col).strip().lower())
    ]

    return {
        "detected_columns": detected,
        "candidates": candidates,
        "confidence": confidence,
        "wide_sales_columns": wide_sales_columns,
        "forecasting_ready": (
            detected["date"] is not None
            and detected["sales_quantity"] is not None
        )
    }
