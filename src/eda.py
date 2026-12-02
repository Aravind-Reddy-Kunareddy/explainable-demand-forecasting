
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


def perform_eda(
    df,
    output_dir="outputs/eda_results",
    date_column="date",
    target_column="sales_quantity",
    product_column="product_id",
    store_column="store_id",
    price_column="price"
):
    """
    Perform generic exploratory data analysis on retail sales data.
    Save all reports, tables and plots in the specified output folder.
    """

    if df is None or df.empty:
        raise ValueError("Input dataset is empty.")

    if date_column not in df.columns:
        raise ValueError(f"Date column '{date_column}' not found.")

    if target_column not in df.columns:
        raise ValueError(f"Sales column '{target_column}' not found.")

    # Create output folder
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    data = df.copy()

    # Prepare required columns
    data[date_column] = pd.to_datetime(
        data[date_column], errors="coerce"
    )

    data[target_column] = pd.to_numeric(
        data[target_column], errors="coerce"
    )

    data = data.dropna(
        subset=[date_column, target_column]
    ).copy()

    if data.empty:
        raise ValueError("No valid date and sales records available.")

    data = data.sort_values(date_column)

    # 1. Overall sales statistics
    statistics = data[target_column].describe().to_frame(
        name="sales_quantity"
    )

    statistics.to_csv(output_dir / "sales_statistics.csv")

    # 2. Missing-value analysis
    missing_values = df.isnull().sum().to_frame(
        name="missing_count"
    )

    missing_values["missing_percentage"] = (
        missing_values["missing_count"] / len(df) * 100
    ).round(2)

    missing_values.to_csv(
        output_dir / "missing_value_analysis.csv"
    )

    # 3. Daily sales trend
    daily_sales = (
        data.groupby(data[date_column].dt.date)[target_column]
        .sum()
        .reset_index()
    )

    daily_sales.columns = ["date", "total_sales"]

    daily_sales.to_csv(
        output_dir / "daily_sales.csv", index=False
    )

    plt.figure(figsize=(12, 5))
    plt.plot(
        pd.to_datetime(daily_sales["date"]),
        daily_sales["total_sales"]
    )
    plt.title("Daily Sales Trend")
    plt.xlabel("Date")
    plt.ylabel("Sales Quantity")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(output_dir / "daily_sales_trend.png", dpi=150)
    plt.close()

    # 4. Weekly sales trend
    weekly_sales = (
        data.set_index(date_column)[target_column]
        .resample("W")
        .sum()
        .reset_index()
    )

    weekly_sales.columns = ["week", "total_sales"]

    weekly_sales.to_csv(
        output_dir / "weekly_sales.csv", index=False
    )

    plt.figure(figsize=(12, 5))
    plt.plot(
        weekly_sales["week"],
        weekly_sales["total_sales"]
    )
    plt.title("Weekly Sales Trend")
    plt.xlabel("Week")
    plt.ylabel("Sales Quantity")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(output_dir / "weekly_sales_trend.png", dpi=150)
    plt.close()

    # 5. Monthly sales trend
    monthly_sales = (
        data.set_index(date_column)[target_column]
        .resample("MS")
        .sum()
        .reset_index()
    )

    monthly_sales.columns = ["month", "total_sales"]

    monthly_sales.to_csv(
        output_dir / "monthly_sales.csv", index=False
    )

    plt.figure(figsize=(12, 5))
    plt.plot(
        monthly_sales["month"],
        monthly_sales["total_sales"],
        marker="o"
    )
    plt.title("Monthly Sales Trend")
    plt.xlabel("Month")
    plt.ylabel("Sales Quantity")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(output_dir / "monthly_sales_trend.png", dpi=150)
    plt.close()

    # 6. Sales distribution
    sales_distribution = (
        pd.cut(data[target_column], bins=30)
        .value_counts()
        .sort_index()
        .reset_index()
    )

    sales_distribution.columns = [
        "sales_range",
        "frequency"
    ]

    sales_distribution["sales_range"] = (
        sales_distribution["sales_range"].astype(str)
    )

    sales_distribution.to_csv(
        output_dir / "sales_distribution.csv",
        index=False
    )

    plt.figure(figsize=(8, 5))
    plt.hist(data[target_column], bins=30)
    plt.title("Sales Quantity Distribution")
    plt.xlabel("Sales Quantity")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(output_dir / "sales_distribution.png", dpi=150)
    plt.close()

    # 7. Product-wise sales analysis
    if product_column in data.columns:

        product_sales = (
            data.groupby(product_column)[target_column]
            .sum()
            .sort_values(ascending=False)
            .reset_index()
        )

        product_sales.columns = [
            "product_id", "total_sales"
        ]

        product_sales.to_csv(
            output_dir / "product_sales.csv", index=False
        )

        top_products = product_sales.head(10)

        plt.figure(figsize=(10, 6))
        plt.barh(
            top_products["product_id"].astype(str)[::-1],
            top_products["total_sales"][::-1]
        )
        plt.title("Top 10 Products by Sales")
        plt.xlabel("Total Sales")
        plt.ylabel("Product")
        plt.tight_layout()
        plt.savefig(output_dir / "top_products.png", dpi=150)
        plt.close()

    # 8. Store-wise sales analysis
    if store_column in data.columns:

        store_sales = (
            data.groupby(store_column)[target_column]
            .sum()
            .sort_values(ascending=False)
            .reset_index()
        )

        store_sales.columns = ["store_id", "total_sales"]

        store_sales.to_csv(
            output_dir / "store_sales.csv", index=False
        )

        plt.figure(figsize=(9, 5))
        plt.bar(
            store_sales["store_id"].astype(str),
            store_sales["total_sales"]
        )
        plt.title("Store-wise Sales Comparison")
        plt.xlabel("Store")
        plt.ylabel("Sales Quantity")
        plt.tight_layout()
        plt.savefig(
            output_dir / "store_sales_comparison.png",
            dpi=150
        )
        plt.close()

    # 9. Event-wise sales analysis
    if "event" in data.columns:

        event_data = data.copy()

        event_data["has_event"] = (
            event_data["event"]
            .fillna("")
            .astype(str)
            .str.strip()
            .ne("")
        )

        daily_event_sales = (
            event_data.groupby(data[date_column].dt.date)
            .agg(
                total_sales=(target_column, "sum"),
                has_event=("has_event", "max")
            )
            .reset_index()
        )

        event_sales = (
            daily_event_sales.groupby("has_event")
            .agg(
                average_daily_sales=("total_sales", "mean"),
                number_of_days=("total_sales", "count")
            )
            .reset_index()
        )

        event_sales["event_status"] = event_sales[
            "has_event"
        ].map({
            True: "Event Recorded",
            False: "No Event Recorded"
        })

        event_sales.to_csv(
            output_dir / "event_sales_comparison.csv",
            index=False
        )

    # 10. Price-demand relationship
    price_analysis = "Price column not available"

    if price_column in data.columns:

        price_data = data[
            [price_column, target_column]
        ].copy()

        price_data[price_column] = pd.to_numeric(
            price_data[price_column],
            errors="coerce"
        )

        price_data = price_data.dropna()

        price_data = price_data[
            price_data[price_column] > 0
        ]

        if len(price_data) >= 2:

            correlation = price_data[
                [price_column, target_column]
            ].corr().iloc[0, 1]

            if pd.notna(correlation):

                price_analysis = (
                    f"Price-sales correlation: {correlation:.4f}"
                )

            chart_data = price_data.rename(
                columns={
                    price_column: "price",
                    target_column: "sales_quantity"
                }
            )

            chart_data.to_csv(
                output_dir / "price_sales_data.csv",
                index=False
            )

    # 11. EDA summary report
    summary = {
        "total_records_analyzed": len(data),
        "unique_dates": data[date_column].nunique(),
        "first_date": str(data[date_column].min().date()),
        "last_date": str(data[date_column].max().date()),
        "total_sales_quantity": float(data[target_column].sum()),
        "average_sales_quantity": float(data[target_column].mean()),
        "median_sales_quantity": float(data[target_column].median()),
        "minimum_sales_quantity": float(data[target_column].min()),
        "maximum_sales_quantity": float(data[target_column].max()),
        "unique_products": (
            int(data[product_column].nunique())
            if product_column in data.columns else "Not available"
        ),
        "unique_stores": (
            int(data[store_column].nunique())
            if store_column in data.columns else "Not available"
        ),
        "price_analysis": price_analysis
    }

    with open(
        output_dir / "eda_summary.txt",
        "w",
        encoding="utf-8"
    ) as file:

        file.write("EXPLORATORY DATA ANALYSIS REPORT\n")
        file.write("=" * 40 + "\n")

        for key, value in summary.items():
            file.write(f"{key}: {value}\n")

    return summary
