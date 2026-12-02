
import pandas as pd
import numpy as np

from src.forecast_pipeline import prepare_uploaded_dataset


def create_test_dataset():
    dates = pd.date_range(
        start="2025-01-01",
        periods=220,
        freq="D"
    )

    products = ["SKU_A101", "SKU_B202"]
    stores = ["Branch_North", "Branch_South"]

    records = []

    for product_index, product in enumerate(products):
        for store_index, store in enumerate(stores):
            for day_index, date in enumerate(dates):

                sales = (
                    10
                    + product_index * 5
                    + store_index * 3
                    + (day_index % 7) * 2
                    + np.sin(day_index / 10) * 3
                )

                records.append({
                    "Transaction_Date": date,
                    "Product_Code": product,
                    "Branch_Name": store,
                    "Units_Dispatched": max(0, round(sales)),
                    "Unit_Price": 100 + product_index * 20
                })

    return pd.DataFrame(records)


if __name__ == "__main__":

    df = create_test_dataset()

    column_mapping = {
        "date": "Transaction_Date",
        "sales_quantity": "Units_Dispatched",
        "product_id": "Product_Code",
        "store_id": "Branch_Name",
        "price": "Unit_Price",
        "event": None,
        "category": None
    }

    print("GENERIC RETAIL DATASET")
    print("Shape:", df.shape)
    print(df.head())

    result = prepare_uploaded_dataset(
        uploaded_df=df,
        column_mapping=column_mapping,
        min_history_days=180,
        train_ratio=0.80,
        output_dir="outputs/generic_pipeline_test"
    )

    print("\nPIPELINE TEST SUCCESSFUL")
    print("Training shape:", result["train_data"].shape)
    print("Validation shape:", result["validation_data"].shape)
