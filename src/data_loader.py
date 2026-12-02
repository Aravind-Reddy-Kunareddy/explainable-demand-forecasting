
import pandas as pd
from pathlib import Path


def load_dataset(file):
    """
    Load a retail dataset from CSV or Excel.
    Accepts a file path or Streamlit uploaded file.
    """

    try:
        filename = file.name if hasattr(file, "name") else str(file)
        extension = Path(filename).suffix.lower()

        if hasattr(file, "seek"):
            file.seek(0)

        if extension == ".csv":
            df = pd.read_csv(file, low_memory=False)

        elif extension in [".xlsx", ".xls"]:
            df = pd.read_excel(file)

        else:
            raise ValueError(
                "Unsupported file format. Upload CSV or Excel."
            )

        if df.empty:
            raise ValueError("The uploaded dataset is empty.")

        return df

    except Exception as e:
        raise ValueError(f"Dataset loading failed: {e}")


def get_dataset_info(df):
    """
    Generate a summary of the uploaded dataset.
    """

    summary = {
        "total_rows": len(df),
        "total_columns": len(df.columns),
        "column_names": df.columns.tolist(),
        "data_types": df.dtypes.astype(str).to_dict(),
        "missing_values": df.isnull().sum().to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
        "memory_usage_mb": round(
            df.memory_usage(deep=True).sum() / (1024 ** 2), 2
        )
    }

    return summary
