
import pandas as pd


def prepare_calendar_events(calendar_df):
    """
    Standardize calendar event data.

    Supports:
    1. Simple calendar: date, event_name
    2. M5 calendar: date, event_name_1, event_type_1,
       event_name_2, event_type_2

    Multiple events on the same date are preserved.
    """

    df = calendar_df.copy()

    # Standardize column names
    df.columns = df.columns.str.strip().str.lower()

    # Validate date column
    if "date" not in df.columns:
        raise ValueError(
            "Calendar file must contain a 'date' column."
        )

    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce"
    )

    df = df.dropna(subset=["date"])

    # Find available event-name columns
    event_columns = [
        col for col in df.columns
        if col == "event_name"
        or (
            col.startswith("event_name_")
            and col.split("_")[-1].isdigit()
        )
    ]

    if not event_columns:
        raise ValueError(
            "Calendar file must contain event_name "
            "or event_name_1, event_name_2, etc."
        )

    # Find corresponding event-type columns
    type_columns = [
        col for col in df.columns
        if col == "event_type"
        or (
            col.startswith("event_type_")
            and col.split("_")[-1].isdigit()
        )
    ]

    def combine_values(row, columns):
        values = []

        for column in columns:
            value = row[column]

            if pd.notna(value) and str(value).strip():
                value = str(value).strip()

                if value not in values:
                    values.append(value)

        return ";".join(values)

    df["event_names"] = df.apply(
        lambda row: combine_values(row, event_columns),
        axis=1
    )

    df["event_types"] = df.apply(
        lambda row: combine_values(row, type_columns),
        axis=1
    )

    # Keep only standardized calendar information
    result = df[
        ["date", "event_names", "event_types"]
    ].copy()

    # Combine events if multiple calendar rows share a date
    result = (
        result.groupby("date", as_index=False)
        .agg({
            "event_names": lambda x: ";".join(
                dict.fromkeys(
                    event
                    for value in x
                    for event in value.split(";")
                    if event
                )
            ),
            "event_types": lambda x: ";".join(
                dict.fromkeys(
                    event
                    for value in x
                    for event in value.split(";")
                    if event
                )
            )
        })
    )

    result["is_event"] = (
        result["event_names"] != ""
    ).astype(int)

    return result
