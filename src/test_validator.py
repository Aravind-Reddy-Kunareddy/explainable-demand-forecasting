
import pandas as pd

from src.data_validator import validate_dataset

# Create sample data with 200 days
df = pd.DataFrame({
    "Order_Date": pd.date_range(
        start="2025-01-01",
        periods=200,
        freq="D"
    ),
    "Units_Dispatched": range(100, 300),
    "SKU_Code": ["SKU_01"] * 200,
    "Branch": ["Store_01"] * 200
})

# Mapping from Step 5
mapping = {
    "date": "Order_Date",
    "sales_quantity": "Units_Dispatched",
    "product_id": "SKU_Code",
    "store_id": "Branch",
    "price": None,
    "event": None,
    "category": None
}

validated_data, report = validate_dataset(
    df,
    mapping,
    min_history_days=180
)

print("\nDATASET VALIDATION REPORT")

for key, value in report.items():
    print(f"{key}: {value}")

print("\nForecasting Ready:", report["forecasting_ready"])
