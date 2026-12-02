
from src.m5_integrator import integrate_m5_dataset

result = integrate_m5_dataset(
    sales_path="data/sales_train_validation.csv",
    calendar_path="data/calendar.csv",
    prices_path="data/sell_prices.csv",
    output_path="outputs/m5_sample_long.csv",
    chunk_size=20,
    max_sales_rows=100
)

print("M5 INTEGRATION SUCCESSFUL")
for key, value in result.items():
    print(f"{key}: {value}")
