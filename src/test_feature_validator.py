
import pandas as pd
from src.feature_engineer import create_features
from src.feature_validator import validate_features

# Load sample dataset
df = pd.read_csv("outputs/m5_sample_long.csv")

# Generate features
featured_df, feature_report = create_features(df)

# Validate features
model_df, validation_report = validate_features(
    featured_df,
    group_columns=["product_id", "store_id"]
)

print("FEATURE VALIDATION REPORT")

for key, value in validation_report.items():
    print(f"{key}: {value}")

print("\nMODEL-READY DATASET")
print(model_df.head())

print("\nModel-ready shape:", model_df.shape)
