
import pandas as pd

from src.column_detector import detect_columns
from src.column_mapper import apply_manual_mapping


# Create a sample retail dataset with unusual column names
df = pd.DataFrame({
    "Order_Date": ["2026-01-01", "2026-01-02"],
    "Units_Dispatched": [120, 150],
    "SKU_Code": ["P101", "P102"],
    "Branch": ["Store_A", "Store_A"],
    "MRP": [50, 60]
})

# Automatic detection
detected = detect_columns(df)

print("AUTOMATIC DETECTION")
print(detected["detected_columns"])


# User manually selects columns
manual_mapping = {
    "date": "Order_Date",
    "sales_quantity": "Units_Dispatched",
    "product_id": "SKU_Code",
    "store_id": "Branch",
    "price": "MRP"
}

# Apply mapping
result = apply_manual_mapping(
    df,
    detected,
    manual_mapping
)

print("\nFINAL COLUMN MAPPING")

for role, column in result["column_mapping"].items():
    print(f"{role}: {column}")

print("\nMissing Required Columns:",
      result["missing_required"])

print("Forecasting Ready:",
      result["forecasting_ready"])
