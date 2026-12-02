
import pandas as pd
from src.preprocessor import preprocess_dataset

# Load the sample M5 integrated dataset
df = pd.read_csv("outputs/m5_sample_long.csv")

# M5 standard column mapping
column_mapping = {
    "date": "date",
    "sales_quantity": "sales_quantity",
    "product_id": "product_id",
    "store_id": "store_id",
    "price": "price"
}

# Run preprocessing
cleaned_df, report = preprocess_dataset(
    df,
    column_mapping
)

print("PREPROCESSING REPORT")

for key, value in report.items():
    print(f"{key}: {value}")

print("\nCLEANED DATASET")
print(cleaned_df.head())

print("\nFinal shape:", cleaned_df.shape)
