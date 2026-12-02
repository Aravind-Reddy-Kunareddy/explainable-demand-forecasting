
REQUIRED_COLUMNS = ["date", "sales_quantity"]

OPTIONAL_COLUMNS = [
    "product_id",
    "store_id",
    "price",
    "event",
    "category"
]


def apply_manual_mapping(df, detected_result, user_mapping=None):

    if user_mapping is None:
        user_mapping = {}

    detected = detected_result["detected_columns"]

    final_mapping = {}

    for role in REQUIRED_COLUMNS + OPTIONAL_COLUMNS:

        if role in user_mapping:
            selected_column = user_mapping[role]
        else:
            selected_column = detected.get(role)

        if selected_column is not None:
            if selected_column not in df.columns:
                raise ValueError(
                    f"Column '{selected_column}' does not exist."
                )

        final_mapping[role] = selected_column

    missing_required = [
        role for role in REQUIRED_COLUMNS
        if final_mapping[role] is None
    ]

    return {
        "column_mapping": final_mapping,
        "missing_required": missing_required,
        "forecasting_ready": len(missing_required) == 0
    }
