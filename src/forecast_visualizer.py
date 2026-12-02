
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


HISTORICAL_PATH = Path("outputs/m5_sample_long.csv")
FORECAST_PATH = Path(
    "outputs/forecast_generation/future_forecasts.csv"
)

OUTPUT_DIR = Path("outputs/forecast_visualization")


def create_forecast_visualizations():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading historical and forecast data...")

    historical = pd.read_csv(HISTORICAL_PATH)
    forecasts = pd.read_csv(FORECAST_PATH)

    historical["date"] = pd.to_datetime(historical["date"])
    forecasts["forecast_date"] = pd.to_datetime(
        forecasts["forecast_date"]
    )

    # 1. Overall daily demand forecast.
    daily_forecast = (
        forecasts.groupby("forecast_date")["predicted_sales"]
        .sum()
        .reset_index()
    )

    daily_forecast.to_csv(
        OUTPUT_DIR / "daily_demand_forecast.csv",
        index=False
    )

    plt.figure(figsize=(12, 6))
    plt.plot(
        daily_forecast["forecast_date"],
        daily_forecast["predicted_sales"],
        marker="o"
    )

    plt.title("Overall Daily Demand Forecast")
    plt.xlabel("Forecast Date")
    plt.ylabel("Predicted Sales Quantity")
    plt.xticks(rotation=45)
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "overall_demand_forecast.png",
        dpi=300
    )
    plt.close()

    # 2. Top 10 products by predicted demand.
    if "product_id" in forecasts.columns:
        product_forecast = (
            forecasts.groupby("product_id")["predicted_sales"]
            .sum()
            .sort_values(ascending=False)
            .head(10)
            .reset_index()
        )

        product_forecast.to_csv(
            OUTPUT_DIR / "top_10_products_forecast.csv",
            index=False
        )

        plt.figure(figsize=(11, 6))
        plt.barh(
            product_forecast["product_id"],
            product_forecast["predicted_sales"]
        )

        plt.title("Top 10 Products by Predicted Demand")
        plt.xlabel("Total Predicted Sales (28 Days)")
        plt.ylabel("Product")
        plt.gca().invert_yaxis()
        plt.tight_layout()

        plt.savefig(
            OUTPUT_DIR / "top_10_products_forecast.png",
            dpi=300
        )
        plt.close()

    # 3. Historical vs forecast for the highest-demand product.
    if "product_id" in forecasts.columns:
        selected_product = forecasts.groupby(
            "product_id"
        )["predicted_sales"].sum().idxmax()

        if "store_id" in forecasts.columns:
            selected_store = (
                forecasts[
                    forecasts["product_id"] == selected_product
                ]
                .groupby("store_id")["predicted_sales"]
                .sum()
                .idxmax()
            )

            forecast_product = forecasts[
                (forecasts["product_id"] == selected_product)
                & (forecasts["store_id"] == selected_store)
            ]

            historical_product = historical[
                (historical["product_id"] == selected_product)
                & (historical["store_id"] == selected_store)
            ]
        else:
            forecast_product = forecasts[
                forecasts["product_id"] == selected_product
            ]

            historical_product = historical[
                historical["product_id"] == selected_product
            ]

        historical_daily = (
            historical_product.groupby("date")["sales_quantity"]
            .sum()
            .reset_index()
            .sort_values("date")
            .tail(90)
        )

        forecast_daily = (
            forecast_product.groupby("forecast_date")["predicted_sales"]
            .sum()
            .reset_index()
            .sort_values("forecast_date")
        )

        plt.figure(figsize=(13, 6))

        plt.plot(
            historical_daily["date"],
            historical_daily["sales_quantity"],
            label="Historical Sales"
        )

        plt.plot(
            forecast_daily["forecast_date"],
            forecast_daily["predicted_sales"],
            label="Predicted Sales",
            marker="o"
        )

        plt.axvline(
            forecast_daily["forecast_date"].min(),
            linestyle="--",
            label="Forecast Starts"
        )

        plt.title(
            f"Historical vs Forecast Sales: {selected_product}"
        )
        plt.xlabel("Date")
        plt.ylabel("Sales Quantity")
        plt.legend()
        plt.xticks(rotation=45)
        plt.grid(alpha=0.3)
        plt.tight_layout()

        plt.savefig(
            OUTPUT_DIR / "historical_vs_forecast.png",
            dpi=300
        )
        plt.close()

    print("\nFORECAST VISUALIZATION COMPLETED")
    print(f"Forecast dates visualized: {len(daily_forecast)}")

    if "product_id" in forecasts.columns:
        print(f"Selected product: {selected_product}")

    print(f"All plots saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    create_forecast_visualizations()
