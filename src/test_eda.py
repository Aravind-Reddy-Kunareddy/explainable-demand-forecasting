
import pandas as pd
from src.eda import perform_eda

# Load integrated M5 sample dataset
df = pd.read_csv("outputs/m5_sample_long.csv")

# Perform EDA
summary = perform_eda(
    df,
    output_dir="outputs/eda_results"
)

print("EDA COMPLETED SUCCESSFULLY")

print("\nEDA SUMMARY")

for key, value in summary.items():
    print(f"{key}: {value}")

print("\nAll EDA results saved in:")
print("outputs/eda_results/")
