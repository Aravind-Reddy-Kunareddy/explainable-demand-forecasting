
import pandas as pd
from src.feature_engineer import create_features

# Load preprocessed dataset
df = pd.read_csv("outputs/m5_sample_long.csv")

# Create features
featured_df, report = create_features(df)

print("FEATURE ENGINEERING REPORT")

for key, value in report.items():
    print(f"{key}: {value}")

print("\nFEATURED DATASET")
print(featured_df.head(35).tail(5))

print("\nFinal shape:", featured_df.shape)

print("\nCreated feature columns:")
print([
    col for col in featured_df.columns
    if col.startswith(("lag_", "rolling_"))
    or col in [
        "day", "month", "year",
        "day_of_week", "week_of_year", "is_weekend"
    ]
])
