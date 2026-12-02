
from src.test_forecast_pipeline import create_test_dataset
from src.forecast_pipeline import prepare_uploaded_dataset
from src.generic_model_trainer import train_uploaded_models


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

    pipeline_result = prepare_uploaded_dataset(
        uploaded_df=df,
        column_mapping=column_mapping,
        min_history_days=180,
        train_ratio=0.80,
        output_dir="outputs/generic_pipeline_test"
    )

    model_result = train_uploaded_models(
        train_data=pipeline_result["train_data"],
        validation_data=pipeline_result["validation_data"],
        feature_columns=pipeline_result["feature_columns"],
        output_dir="outputs/generic_model_training"
    )

    print("\nMODEL TRAINING COMPLETED")

    print("\nMODEL COMPARISON:")
    print(model_result["comparison"].to_string(index=False))

    print("\nBEST MODEL:")
    print(model_result["best_model"])

    print("\nResults saved in: outputs/generic_model_training")
