
import pandas as pd


def investigate_demand(
    df,
    selected_date,
    product_id=None,
    store_id=None,
    date_column="date",
    target_column="sales_quantity"
):
    """
    Investigate demand changes and recorded events
    on a selected date.
    """

    data = df.copy()

    data[date_column] = pd.to_datetime(data[date_column])
    selected_date = pd.to_datetime(selected_date)

    # Filter product
    if product_id is not None and "product_id" in data.columns:
        data = data[data["product_id"] == product_id]

    # Filter store
    if store_id is not None and "store_id" in data.columns:
        data = data[data["store_id"] == store_id]

    data = data.sort_values(date_column).reset_index(drop=True)

    selected_rows = data[data[date_column] == selected_date]

    if selected_rows.empty:
        raise ValueError("No sales data found for the selected date.")

    actual_sales = float(selected_rows.iloc[0][target_column])

    # Historical sales analysis
    history = data[data[date_column] < selected_date]

    if len(history) < 7:
        raise ValueError("Not enough historical data before this date.")

    previous_7 = history.tail(7)[target_column]
    previous_28 = history.tail(28)[target_column]

    average_7 = float(previous_7.mean())
    average_28 = float(previous_28.mean())

    change_7 = (
        ((actual_sales - average_7) / average_7) * 100
        if average_7 > 0 else None
    )

    change_28 = (
        ((actual_sales - average_28) / average_28) * 100
        if average_28 > 0 else None
    )

    # Classify demand movement
    if change_7 is None:
        demand_status = "Cannot determine"
    elif change_7 >= 30:
        demand_status = "Unusual demand spike"
    elif change_7 <= -30:
        demand_status = "Unusual demand drop"
    else:
        demand_status = "Normal demand variation"

    # Event investigation
    if "event" in data.columns:
        event_rows = selected_rows[
            selected_rows["event"].notna()
            & (selected_rows["event"].astype(str).str.strip() != "")
        ]

        if not event_rows.empty:
            event_names = sorted(
                set(
                    event_rows["event"]
                    .astype(str)
                    .str.split(",")
                    .explode()
                    .str.strip()
                )
                - {""}
            )

            event_information = ", ".join(event_names)
            event_status = "Recorded event found"
        else:
            event_information = None
            event_status = "No event recorded for this date"
    else:
        event_information = None
        event_status = (
            "Event information unavailable in uploaded dataset"
        )

    return {
        "selected_date": selected_date,
        "actual_sales": actual_sales,
        "average_7_days": average_7,
        "average_28_days": average_28,
        "change_vs_7_days": change_7,
        "change_vs_28_days": change_28,
        "demand_status": demand_status,
        "event_status": event_status,
        "event_information": event_information
    }
