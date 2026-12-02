
import pandas as pd


def process_event_calendar(calendar_df):
    """
    Standardize an uploaded calendar dataset.

    Supports:
    - date + event_name
    - date + event_name_1 (M5 format)
    """

    calendar = calendar_df.copy()

    # Detect date column
    date_column = next(
        (
            col for col in calendar.columns
            if col.strip().lower() == "date"
        ),
        None
    )

    # Detect event column
    event_column = next(
        (
            col for col in calendar.columns
            if col.strip().lower() in [
                "event_name",
                "event_name_1"
            ]
        ),
        None
    )

    if date_column is None:
        raise ValueError("Calendar file must contain a date column.")

    if event_column is None:
        raise ValueError(
            "Calendar file must contain event_name or event_name_1."
        )

    calendar = calendar[[date_column, event_column]].copy()

    calendar.columns = ["date", "event_name"]

    calendar["date"] = pd.to_datetime(
        calendar["date"], errors="coerce"
    )

    calendar["event_name"] = (
        calendar["event_name"]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    calendar = calendar.dropna(subset=["date"])

    calendar = calendar.drop_duplicates(
        subset=["date"],
        keep="first"
    )

    return calendar


def merge_event_calendar(sales_df, calendar_df):
    """
    Merge calendar events into daily sales data using date.
    """

    sales = sales_df.copy()

    sales["date"] = pd.to_datetime(sales["date"])

    calendar = process_event_calendar(calendar_df)

    result = sales.merge(
        calendar,
        on="date",
        how="left"
    )

    result["event_name"] = (
        result["event_name"].fillna("")
    )

    return result
