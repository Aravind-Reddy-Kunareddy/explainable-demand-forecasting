
import pandas as pd
from pathlib import Path


def integrate_m5_dataset(
    sales_path,
    calendar_path,
    prices_path,
    output_path="outputs/m5_long_format.csv",
    chunk_size=100,
    max_sales_rows=None
):
    """
    Convert M5 wide-format sales data into long format
    and merge calendar and price information.

    max_sales_rows:
        Use a small number (e.g. 100) for testing.
        Use None to process the complete sales file.
    """

    sales_path = Path(sales_path)
    calendar_path = Path(calendar_path)
    prices_path = Path(prices_path)
    output_path = Path(output_path)

    # Check input files
    for path in [sales_path, calendar_path, prices_path]:
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Load calendar
    calendar = pd.read_csv(calendar_path)

    required_calendar = ["d", "date", "wm_yr_wk"]
    if not all(col in calendar.columns for col in required_calendar):
        raise ValueError("Calendar file is missing required columns.")

    calendar["date"] = pd.to_datetime(calendar["date"])

    calendar_columns = [
        col for col in [
            "d", "date", "wm_yr_wk",
            "weekday", "month", "year",
            "event_name_1", "event_type_1",
            "snap_CA", "snap_TX", "snap_WI"
        ]
        if col in calendar.columns
    ]

    calendar = calendar[calendar_columns].copy()

    # Load prices
    prices = pd.read_csv(prices_path)

    required_prices = [
        "store_id", "item_id", "wm_yr_wk", "sell_price"
    ]
    if not all(col in prices.columns for col in required_prices):
        raise ValueError("Prices file is missing required columns.")

    prices["wm_yr_wk"] = pd.to_numeric(
        prices["wm_yr_wk"], errors="coerce"
    )

    # Identify daily sales columns
    sales_columns = pd.read_csv(sales_path, nrows=0).columns.tolist()

    daily_columns = [
        col for col in sales_columns
        if col.startswith("d_") and col[2:].isdigit()
    ]

    if not daily_columns:
        raise ValueError("No M5 daily sales columns (d_1, d_2, ...) found.")

    id_columns = [
        col for col in sales_columns
        if col not in daily_columns
    ]

    processed_rows = 0
    first_chunk = True

    reader = pd.read_csv(
        sales_path,
        chunksize=chunk_size,
        nrows=max_sales_rows
    )

    for chunk in reader:

        # Convert wide daily sales columns into long format
        long_df = chunk.melt(
            id_vars=id_columns,
            value_vars=daily_columns,
            var_name="d",
            value_name="sales_quantity"
        )

        # Attach actual dates and calendar information
        long_df = long_df.merge(
            calendar,
            on="d",
            how="left"
        )

        # Attach prices
        long_df = long_df.merge(
            prices,
            on=["store_id", "item_id", "wm_yr_wk"],
            how="left"
        )

        # Standardize important column names
        long_df = long_df.rename(columns={
            "item_id": "product_id",
            "sell_price": "price"
        })

        # Keep a common forecasting structure
        standard_columns = [
            "date",
            "product_id",
            "store_id",
            "sales_quantity",
            "price"
        ]

        optional_columns = [
            col for col in [
                "id", "dept_id", "cat_id", "state_id",
                "d", "wm_yr_wk", "weekday", "month", "year",
                "event_name_1", "event_type_1",
                "snap_CA", "snap_TX", "snap_WI"
            ]
            if col in long_df.columns
        ]

        final_columns = standard_columns + [
            col for col in optional_columns
            if col not in standard_columns
        ]

        long_df = long_df[final_columns]

        # Append each chunk to the output file
        long_df.to_csv(
            output_path,
            mode="w" if first_chunk else "a",
            header=first_chunk,
            index=False
        )

        first_chunk = False
        processed_rows += len(chunk)

    if first_chunk:
        raise ValueError("No sales records were processed.")

    return {
        "output_file": str(output_path),
        "sales_records_processed": processed_rows,
        "daily_columns": len(daily_columns),
        "output_rows": processed_rows * len(daily_columns)
    }
