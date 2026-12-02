
import streamlit as st
import pandas as pd
from pathlib import Path

from src.column_detector import detect_columns
from src.column_mapper import apply_manual_mapping
from src.forecast_pipeline import prepare_uploaded_dataset
from src.demand_explanation import investigate_demand

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Explainable Demand Forecasting",
    page_icon="📊",
    layout="wide"
)


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "training_result" not in st.session_state:
    st.session_state.training_result = None

if "eda_summary" not in st.session_state:
    st.session_state.eda_summary = None

if "uploaded_data" not in st.session_state:
    st.session_state.uploaded_data = None

if "uploaded_file_name" not in st.session_state:
    st.session_state.uploaded_file_name = None

if "uploaded_file_size" not in st.session_state:
    st.session_state.uploaded_file_size = None

if "column_mapping" not in st.session_state:
    st.session_state.column_mapping = None

if "mapping_confirmed" not in st.session_state:
    st.session_state.mapping_confirmed = False

if "pipeline_result" not in st.session_state:
    st.session_state.pipeline_result = None

if "dataset_signature" not in st.session_state:
    st.session_state.dataset_signature = None

if "detected_columns" not in st.session_state:
    st.session_state.detected_columns = None

if "forecast_df" not in st.session_state:
    st.session_state.forecast_df = None

if "forecast_days" not in st.session_state:
    st.session_state.forecast_days = 30

if "explanation_result" not in st.session_state:
    st.session_state.explanation_result = None


# --------------------------------------------------
# APPLICATION TITLE
# --------------------------------------------------

st.title("📊 Explainable Demand Forecasting Platform")

st.markdown(
    """
    Upload your business sales data to analyze historical demand,
    compare forecasting models, and generate future demand predictions.
    """
)

st.divider()


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select a page",
    [
        "Overview",
        "Data Preprocessing",
        "Data Analysis",
        "Model Training",
        "Demand Forecasting",
        "Explainability"
    ]
)


# --------------------------------------------------
# OVERVIEW PAGE
# --------------------------------------------------


if page == "Overview":

    st.title("Explainable Demand Forecasting Platform")

    st.markdown("""
    ### Project Overview

    This project develops a machine learning-based demand
    forecasting platform that predicts future product demand
    using historical retail sales data.

    The platform helps businesses understand historical sales
    patterns, forecast upcoming demand, compare forecasting
    models, and understand the factors influencing predictions.
    """)

    st.divider()

    st.subheader("Project Workflow")

    st.markdown("""
    **1. Data Preprocessing**
    - Upload CSV or Excel sales datasets.
    - Automatically detect and manually map columns.
    - Validate and clean the uploaded data.
    - Aggregate sales into daily records.
    - Prepare data for forecasting.

    **2. Feature Engineering**
    - Calendar features.
    - Lag features.
    - Rolling statistics.
    - Event indicator.

    **3. Exploratory Data Analysis**
    - Sales trends and distributions.
    - Product-wise and store-wise sales analysis.
    - Event-wise sales comparison.
    - Price versus sales analysis.

    **4. Model Training**
    - Seasonal Naive
    - Random Forest
    - LightGBM

    **5. Model Evaluation**
    Models are evaluated using:
    - Mean Absolute Error (MAE)
    - Root Mean Squared Error (RMSE)
    - Weighted Absolute Percentage Error (WAPE)

    The model with the lowest validation WAPE is selected.

    **6. Demand Forecasting**
    - Generate consecutive daily demand predictions.
    - Select a forecast horizon between 7 and 90 days.
    - View product-wise and store-wise forecasts.
    - Download forecast results.

    **7. Explainable AI**
    - Explain individual future predictions using SHAP.
    - Identify features increasing or decreasing predicted demand.
    - Investigate events associated with forecast dates.
    """)

    st.divider()

    st.subheader("Technology Stack")

    col1, col2, col3 = st.columns(3)

    col1.markdown("""
    **Programming**
    - Python
    - Pandas
    - NumPy
    """)

    col2.markdown("""
    **Machine Learning**
    - Scikit-learn
    - LightGBM
    - SHAP
    """)

    col3.markdown("""
    **Application**
    - Streamlit
    - Matplotlib
    - Seaborn
    """)

    st.divider()

    st.info(
        "The main objective is to combine accurate demand "
        "forecasting with interpretable machine learning "
        "to support better business decisions."
    )




# --------------------------------------------------
# DATA UPLOAD PAGE
# --------------------------------------------------

elif page == "Data Preprocessing":

    st.header("Upload Your Dataset")

    st.write(
        "Upload a CSV or Excel file containing historical "
        "business sales or demand information."
    )

    uploaded_file = st.file_uploader(
        "Choose your dataset",
        type=["csv", "xlsx", "xls"]
    )

    if uploaded_file is not None:

        try:

            # CHECK WHETHER A NEW FILE WAS UPLOADED

            current_signature = (
                uploaded_file.name,
                uploaded_file.size
            )

            if current_signature != st.session_state.dataset_signature:

                st.session_state.dataset_signature = current_signature
            
                st.session_state.column_mapping = None
                st.session_state.mapping_confirmed = False
                st.session_state.pipeline_result = None
            
                st.session_state.eda_summary = None
                st.session_state.training_result = None

            # READ CSV OR EXCEL FILE

            filename = uploaded_file.name.lower()

            if filename.endswith(".csv"):

                uploaded_file.seek(0)

                try:
                    df = pd.read_csv(
                        uploaded_file,
                        encoding="utf-8-sig"
                    )

                except UnicodeDecodeError:

                    uploaded_file.seek(0)

                    df = pd.read_csv(
                        uploaded_file,
                        encoding="cp1252"
                    )

            else:

                uploaded_file.seek(0)

                df = pd.read_excel(uploaded_file)

                # Handle CSV content stored inside an Excel file
                if df.shape[1] == 1 and "," in str(df.columns[0]):

                    uploaded_file.seek(0)

                    raw_df = pd.read_excel(
                        uploaded_file,
                        header=None
                    )

                    split_df = raw_df.iloc[:, 0].astype(str).str.split(
                        ",",
                        expand=True
                    )

                    split_df.columns = split_df.iloc[0].str.strip()

                    df = split_df.iloc[1:].reset_index(drop=True)

                    df.columns = df.columns.str.strip()

                    for column in df.columns:
                        df[column] = df[column].str.strip()

            # STORE DATASET

            st.session_state.uploaded_data = df

            st.success("Dataset uploaded successfully!")

            # DATASET PREVIEW

            st.subheader("Dataset Preview")

            st.dataframe(
                df.head(10),
                use_container_width=True
            )

            # DATASET INFORMATION

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Total Records",
                f"{df.shape[0]:,}"
            )

            col2.metric(
                "Total Columns",
                df.shape[1]
            )

            col3.metric(
                "Missing Values",
                f"{df.isna().sum().sum():,}"
            )

            st.write("Dataset Shape:", df.shape)

            # ------------------------------------------
            # AUTOMATIC BACKEND COLUMN DETECTION
            # ------------------------------------------

            detected_result = detect_columns(df)

            detected_columns = detected_result["detected_columns"]

            # Build mapping automatically
            roles = [
                "date",
                "sales_quantity",
                "product_id",
                "store_id",
                "price",
                "category"
            ]

            user_mapping = {
                role: detected_columns.get(role)
                for role in roles
            }

            mapping_result = apply_manual_mapping(
                df,
                detected_result,
                user_mapping
            )

            if not mapping_result["forecasting_ready"]:

                st.error(
                    "Automatic detection could not identify the "
                    "required date and sales quantity columns. "
                    "Please check your dataset."
                )

            else:

                st.session_state.column_mapping = (
                    mapping_result["column_mapping"]
                )

                st.session_state.mapping_confirmed = True

                # DATA PROCESSING

                st.divider()

                st.subheader("Data Processing")

                if st.button("Start Data Processing"):

                    try:

                        with st.spinner(
                            "Processing your dataset. Please wait..."
                        ):

                            pipeline_result = prepare_uploaded_dataset(
                                uploaded_df=st.session_state.uploaded_data,
                                column_mapping=st.session_state.column_mapping,
                                min_history_days=180
                            )

                            st.session_state.pipeline_result = pipeline_result

                        st.success(
                            "Data processing completed successfully!"
                        )

                    except Exception as error:

                        st.error(
                            f"Data processing failed: {error}"
                        )

                # DISPLAY PIPELINE RESULT

                if st.session_state.pipeline_result is not None:

                    st.divider()

                    st.subheader("Data Processing Results")

                    st.success(
                        "Data processing completed successfully!"
                    )

                    features_used = [
                        "day",
                        "month",
                        "year",
                        "day_of_week",
                        "week_of_year",
                        "is_weekend",
                        "lag_7",
                        "lag_14",
                        "lag_28",
                        "rolling_mean_7",
                        "rolling_std_7",
                        "rolling_mean_28",
                        "rolling_std_28"
                    ]

                    st.markdown("**Features Used for Forecasting**")

                    feature_df = pd.DataFrame({
                        "No.": range(1, len(features_used) + 1),
                        "Feature Name": features_used
                    })

                    st.dataframe(
                        feature_df,
                        use_container_width=True,
                        hide_index=True
                    )

                    st.success(
                        "Processed data and generated files are saved in "
                        "`outputs/forecast_pipeline/`."
                    )

        except Exception as error:

            st.error(
                f"Unable to read or process the uploaded file: {error}"
            )

    else:

        st.info(
            "Please upload a CSV or Excel file to continue."
        )




# --------------------------------------------------
# DATA ANALYSIS PAGE
# --------------------------------------------------

elif page == "Data Analysis":

    st.header("Exploratory Data Analysis")

    st.write(
        "Explore historical sales patterns, distributions, "
        "product performance and store performance."
    )

    historical_path = Path(
        "outputs/forecast_pipeline/daily_sales.csv"
    )

    output_dir = Path("outputs/eda_results")

    if not historical_path.exists():

        st.warning(
            "Please complete Data Upload and Data Processing first."
        )

    else:

        from src.eda import perform_eda

        if st.button("Run Exploratory Data Analysis"):

            try:

                with st.spinner("Performing data analysis..."):

                    eda_df = pd.read_csv(historical_path)

                    summary = perform_eda(eda_df)

                st.session_state.eda_summary = summary

                st.success(
                    "Exploratory Data Analysis completed successfully!"
                )

            except Exception as error:

                st.error(f"EDA failed: {error}")

        # Display results after analysis
        if st.session_state.get("eda_summary") is not None:

            summary = st.session_state.eda_summary

            # ------------------------------------------
            # EDA SUMMARY
            # ------------------------------------------

            st.divider()
            st.subheader("EDA Summary")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Total Records",
                f"{summary['total_records_analyzed']:,}"
            )

            col2.metric(
                "Unique Dates",
                f"{summary['unique_dates']:,}"
            )

            col3.metric(
                "Total Sales",
                f"{summary['total_sales_quantity']:,.2f}"
            )

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Average Sales",
                f"{summary['average_sales_quantity']:.2f}"
            )

            col2.metric(
                "Minimum Sales",
                f"{summary['minimum_sales_quantity']:.2f}"
            )

            col3.metric(
                "Maximum Sales",
                f"{summary['maximum_sales_quantity']:.2f}"
            )

            st.write(
                f"**Analysis Period:** {summary['first_date']} "
                f"to {summary['last_date']}"
            )

            st.write(
                f"**Unique Products:** {summary['unique_products']}"
            )

            st.write(
                f"**Unique Stores:** {summary['unique_stores']}"
            )

            # ------------------------------------------
            # SALES TREND ANALYSIS
            # ------------------------------------------

            st.divider()
            st.subheader("Sales Trend Analysis")

            col1, col2 = st.columns(2)

            with col1:

                st.write("Daily Sales Trend")

                daily_path = output_dir / "daily_sales.csv"

                if daily_path.exists():

                    daily_df = pd.read_csv(daily_path)

                    daily_df["date"] = pd.to_datetime(
                        daily_df["date"]
                    )

                    st.line_chart(
                        daily_df.set_index("date")["total_sales"]
                    )

            with col2:

                st.write("Weekly Sales Trend")

                weekly_path = output_dir / "weekly_sales.csv"

                if weekly_path.exists():

                    weekly_df = pd.read_csv(weekly_path)

                    weekly_df["week"] = pd.to_datetime(
                        weekly_df["week"]
                    )

                    st.line_chart(
                        weekly_df.set_index("week")["total_sales"]
                    )

            # Monthly sales
            st.subheader("Monthly Sales Trend")

            monthly_path = output_dir / "monthly_sales.csv"

            if monthly_path.exists():

                monthly_df = pd.read_csv(monthly_path)

                monthly_df["month"] = pd.to_datetime(
                    monthly_df["month"]
                )

                st.line_chart(
                    monthly_df.set_index("month")["total_sales"]
                )

            # ------------------------------------------
            # SALES DISTRIBUTION
            # ------------------------------------------

            st.divider()
            st.subheader("Sales Distribution")

            distribution_path = (
                output_dir / "sales_distribution.csv"
            )

            if distribution_path.exists():

                distribution_df = pd.read_csv(
                    distribution_path
                )

                st.bar_chart(
                    distribution_df.set_index(
                        "sales_range"
                    )["frequency"]
                )

            # ------------------------------------------
            # PRODUCT AND STORE ANALYSIS
            # ------------------------------------------

            st.divider()
            st.subheader("Product and Store Analysis")

            col1, col2 = st.columns(2)

            with col1:

                product_path = output_dir / "product_sales.csv"

                if product_path.exists():

                    st.write("Product-wise Sales")

                    product_df = pd.read_csv(product_path)

                    product_df = product_df.sort_values(
                        "total_sales",
                        ascending=False
                    ).head(10)

                    st.bar_chart(
                        product_df.set_index(
                            "product_id"
                        )["total_sales"]
                    )

                else:

                    st.info("Product-wise analysis is unavailable.")

            with col2:

                store_path = output_dir / "store_sales.csv"

                if store_path.exists():

                    st.write("Store-wise Sales")

                    store_df = pd.read_csv(store_path)

                    store_df = store_df.sort_values(
                        "total_sales",
                        ascending=False
                    )

                    st.bar_chart(
                        store_df.set_index(
                            "store_id"
                        )["total_sales"]
                    )

                else:

                    st.info("Store-wise analysis is unavailable.")

            # ------------------------------------------
            # EVENT-WISE SALES ANALYSIS
            # ------------------------------------------

            st.divider()
            st.subheader("Event-wise Sales Comparison")

            event_path = (
                output_dir / "event_sales_comparison.csv"
            )

            if event_path.exists():

                event_df = pd.read_csv(event_path)

                if not event_df.empty:

                    st.bar_chart(
                        event_df.set_index(
                            "event_status"
                        )["average_daily_sales"]
                    )

                    st.dataframe(
                        event_df[
                            [
                                "event_status",
                                "average_daily_sales",
                                "number_of_days"
                            ]
                        ],
                        use_container_width=True,
                        hide_index=True
                    )

                    st.caption(
                        "Comparison of average daily sales on dates "
                        "with and without recorded events. "
                        "This does not establish causation."
                    )

                else:

                    st.info("No event comparison data is available.")

            else:

                st.info(
                    "Event analysis is unavailable because "
                    "no event information was found."
                )

            # ------------------------------------------
            # PRICE ANALYSIS
            # ------------------------------------------

            st.divider()
            st.subheader("Price vs Sales Analysis")

            price_path = output_dir / "price_sales_data.csv"

            if price_path.exists():

                price_df = pd.read_csv(price_path)

                st.scatter_chart(
                    price_df,
                    x="price",
                    y="sales_quantity"
                )

            else:

                st.info(
                    "Price analysis is unavailable because "
                    "price information was not provided."
                )

            # ------------------------------------------
            # FINAL OUTPUT
            # ------------------------------------------

            st.divider()

            st.success(
                "EDA reports, tables and charts are saved in "
                "`outputs/eda_results/`."
            )




# --------------------------------------------------
# MODEL TRAINING PAGE
# --------------------------------------------------

elif page == "Model Training":

    st.header("Model Training and Evaluation")

    st.write(
        "Compare forecasting models using validation performance."
    )

    if st.button("Train Models", type="primary"):

        try:
            from src.model_trainer import train_and_evaluate

            with st.spinner("Training models..."):
                train_and_evaluate()

            st.session_state.training_result = True
            st.success("Model training completed!")

        except Exception as error:
            st.error(f"Model training failed: {error}")

    # --------------------------------------------------
    # LOAD SAVED MODEL RESULTS
    # --------------------------------------------------

    comparison_path = Path(
        "outputs/model_training/model_comparison.csv"
    )

    best_model_path = Path(
        "outputs/model_training/best_model.txt"
    )

    if comparison_path.exists():

        results_df = pd.read_csv(comparison_path)

        if results_df.empty:
            st.warning("No model evaluation results found.")

        else:

            # Find columns regardless of capitalization
            column_lookup = {
                str(col).strip().lower(): col
                for col in results_df.columns
            }

            def find_column(names):
                for name in names:
                    if name.lower() in column_lookup:
                        return column_lookup[name.lower()]
                return None

            model_col = find_column([
                "model", "model_name", "Model_Name"
            ])

            mae_col = find_column(["mae"])
            rmse_col = find_column(["rmse"])
            wape_col = find_column(["wape"])

            time_col = find_column([
                "training_time_seconds",
                "training_time",
                "training_time_sec",
                "training_seconds"
            ])

            if model_col is None:
                st.error(
                    "Model name column not found in model_comparison.csv."
                )

            elif mae_col is None or rmse_col is None or wape_col is None:
                st.error(
                    "MAE, RMSE or WAPE columns are missing from "
                    "model_comparison.csv."
                )

            else:

                results_df[mae_col] = pd.to_numeric(
                    results_df[mae_col], errors="coerce"
                )

                results_df[rmse_col] = pd.to_numeric(
                    results_df[rmse_col], errors="coerce"
                )

                results_df[wape_col] = pd.to_numeric(
                    results_df[wape_col], errors="coerce"
                )

                # WAPE may be stored as a fraction or percentage
                wape_values = results_df[wape_col]

                if wape_values.dropna().empty:
                    st.error("WAPE values are unavailable.")

                else:

                    wape_multiplier = (
                        100 if wape_values.max() <= 1 else 1
                    )

                    results_df["Forecast Accuracy (%)"] = (
                        100 - wape_values * wape_multiplier
                    ).clip(lower=0, upper=100)

                    # --------------------------------------------------
                    # BEST MODEL
                    # --------------------------------------------------

                    st.divider()
                    st.subheader("Best Performing Model")
                    
                    if best_model_path.exists():
                        best_model_text = best_model_path.read_text(
                            encoding="utf-8"
                        ).strip()
                    
                        best_model = best_model_text.split(":")[-1].strip().splitlines()[0]
                    
                    else:
                        best_row = results_df.loc[results_df[wape_col].idxmin()]
                        best_model = best_row[model_col]
                    
                    st.success(f"🏆 {best_model}")

                    # --------------------------------------------------
                    # MODEL COMPARISON TABLE
                    # --------------------------------------------------

                    st.divider()
                    st.subheader("Model Performance Comparison")

                    display_df = pd.DataFrame({
                        "Model": results_df[model_col],
                        "MAE": results_df[mae_col],
                        "RMSE": results_df[rmse_col],
                        "WAPE (%)": (
                            results_df[wape_col] * wape_multiplier
                        ),
                        "Forecast Accuracy (%)": results_df[
                            "Forecast Accuracy (%)"
                        ]
                    })

                    if time_col is not None:
                        display_df["Training Time (seconds)"] = (
                            pd.to_numeric(
                                results_df[time_col],
                                errors="coerce"
                            )
                        )

                    st.dataframe(
                        display_df.round(4),
                        use_container_width=True,
                        hide_index=True
                    )

                    # --------------------------------------------------
                    # VISUAL COMPARISON
                    # --------------------------------------------------

                    st.divider()
                    st.subheader("Model Comparison Visualizations")

                    chart_df = display_df.set_index("Model")

                    col1, col2 = st.columns(2)

                    with col1:
                        st.markdown("**Forecast Accuracy (%)**")
                        st.bar_chart(
                            chart_df[["Forecast Accuracy (%)"]]
                        )

                    with col2:
                        st.markdown("**WAPE (%)**")
                        st.bar_chart(
                            chart_df[["WAPE (%)"]]
                        )

                    col3, col4 = st.columns(2)

                    with col3:
                        st.markdown("**Mean Absolute Error (MAE)**")
                        st.bar_chart(
                            chart_df[["MAE"]]
                        )

                    with col4:
                        st.markdown("**Root Mean Squared Error (RMSE)**")
                        st.bar_chart(
                            chart_df[["RMSE"]]
                        )

                    if "Training Time (seconds)" in chart_df.columns:

                        st.markdown("**Training Time Comparison**")

                        st.bar_chart(
                            chart_df[["Training Time (seconds)"]]
                        )

                    # --------------------------------------------------
                    # MODEL SELECTION
                    # --------------------------------------------------

                    st.divider()
                    st.subheader("Model Selection")

                    st.write(
                        "The model with the lowest validation WAPE "
                        "is selected as the best forecasting model."
                    )

    else:

        st.info(
            "No model results found. Click 'Train Models' to "
            "train and evaluate the forecasting models."
        )





# --------------------------------------------------
# DEMAND FORECASTING PAGE
# --------------------------------------------------

elif page == "Demand Forecasting":

    st.title("Demand Forecasting")

    st.write(
        "Generate future demand predictions "
        "using the selected best-performing model."
    )

    forecast_days = st.slider(
        "Select Forecast Horizon (Days)",
        min_value=7,
        max_value=90,
        value=30,
        step=1
    )

    forecast_output_dir = Path("outputs/demand_forecasting")

    forecast_path = (
        forecast_output_dir / "future_forecast.csv"
    )

    if st.button("Generate Demand Forecast"):

        try:

            from src.forecast_generator import generate_forecast

            historical_path = Path(
                "outputs/forecast_pipeline/daily_sales.csv"
            )

            if not historical_path.exists():

                st.error(
                    "Historical sales data not found. "
                    "Please complete Data Processing first."
                )

            else:

                historical_df = pd.read_csv(historical_path)

                with st.spinner(
                    "Generating future demand forecasts..."
                ):

                    forecast_df = generate_forecast(
                        historical_df=historical_df,
                        forecast_days=forecast_days
                    )

                    # SAVE FORECAST FOR EXPLAINABILITY

                    forecast_output_dir.mkdir(
                        parents=True,
                        exist_ok=True
                    )

                    forecast_df.to_csv(
                        forecast_path,
                        index=False
                    )

                st.success(
                    "Demand forecast generated and saved successfully!"
                )

                st.subheader("Forecast Results")

                st.dataframe(
                    forecast_df,
                    use_container_width=True,
                    hide_index=True
                )

                # PRODUCT-WISE FORECAST

                st.subheader("Individual Product Demand Forecast")

                chart_data = forecast_df.copy()

                if "product_id" in chart_data.columns:

                    products = sorted(
                        chart_data["product_id"]
                        .dropna()
                        .unique()
                        .tolist(),
                        key=str
                    )

                    if products:

                        selected_product = st.selectbox(
                            "Select Product",
                            products,
                            key="forecast_product"
                        )

                        chart_data = chart_data[
                            chart_data["product_id"].astype(str)
                            == str(selected_product)
                        ]

                if "store_id" in chart_data.columns:

                    stores = sorted(
                        chart_data["store_id"]
                        .dropna()
                        .unique()
                        .tolist(),
                        key=str
                    )

                    if stores:

                        selected_store = st.selectbox(
                            "Select Store",
                            stores,
                            key="forecast_store"
                        )

                        chart_data = chart_data[
                            chart_data["store_id"].astype(str)
                            == str(selected_store)
                        ]

                chart_data["date"] = pd.to_datetime(
                    chart_data["date"]
                )

                chart_data = chart_data.sort_values("date")

                st.line_chart(
                    chart_data.set_index("date")["predicted_sales"]
                )

                st.caption(
                    "Daily predicted sales for the selected product and store."
                )

                # DOWNLOAD FORECAST

                csv_data = forecast_df.to_csv(index=False)

                st.download_button(
                    label="Download Forecast CSV",
                    data=csv_data,
                    file_name="future_demand_forecast.csv",
                    mime="text/csv"
                )

                st.info(
                    f"Forecast generated for the next {forecast_days} days."
                )

                st.success(
                    f"Forecast saved at: {forecast_path}"
                )

        except Exception as error:

            st.error(
                f"Forecast generation failed: {error}"
            )

    # SHOW EXISTING FORECAST WHEN RETURNING TO PAGE

    # elif forecast_path.exists():

    #     st.info(
    #         "A previously generated forecast is available. "
    #         "Generate a new forecast to update it."
    #     )


# --------------------------------------------------
# DEMAND FORECASTING PAGE
# --------------------------------------------------

elif page == "Demand Forecasting":

    st.title("Demand Forecasting")

    st.write(
        "Generate future demand predictions "
        "using the selected best-performing model."
    )

    forecast_days = st.slider(
        "Select Forecast Horizon (Days)",
        min_value=7,
        max_value=90,
        value=30,
        step=1
    )

    if st.button("Generate Demand Forecast"):

        try:

            from src.forecast_generator import generate_forecast

            historical_path = Path(
                "outputs/forecast_pipeline/daily_sales.csv"
            )

            if not historical_path.exists():

                st.error(
                    "Historical sales data not found. "
                    "Please complete Data Processing first."
                )

            else:

                historical_df = pd.read_csv(historical_path)

                with st.spinner(
                    "Generating future demand forecasts..."
                ):

                    outputs/demand_forecasting/future_forecast.csv

                st.success("Demand forecast generated successfully!")

                st.subheader("Forecast Results")

                st.dataframe(
                    forecast_df,
                    use_container_width=True
                )

                st.subheader("Individual Product Demand Forecast")

                chart_data = forecast_df.copy()

                if "product_id" in chart_data.columns:

                    products = sorted(
                        chart_data["product_id"].dropna().unique().tolist(),
                        key=str
                    )

                    selected_product = st.selectbox(
                        "Select Product",
                        products
                    )

                    chart_data = chart_data[
                        chart_data["product_id"] == selected_product
                    ]

                if "store_id" in chart_data.columns:

                    stores = sorted(
                        chart_data["store_id"].dropna().unique().tolist(),
                        key=str
                    )

                    selected_store = st.selectbox(
                        "Select Store",
                        stores
                    )

                    chart_data = chart_data[
                        chart_data["store_id"] == selected_store
                    ]

                chart_data = chart_data.sort_values("date")

                st.line_chart(
                    chart_data.set_index("date")["predicted_sales"]
                )

                st.caption(
                    "Daily predicted sales for the selected product and store."
                )

                csv_data = forecast_df.to_csv(index=False)

                st.download_button(
                    label="Download Forecast CSV",
                    data=csv_data,
                    file_name="future_demand_forecast.csv",
                    mime="text/csv"
                )

                st.info(
                    f"Forecast generated for the next {forecast_days} days."
                )

        except Exception as error:

            st.error(
                f"Forecast generation failed: {error}"
            )



# --------------------------------------------------
# EXPLAINABILITY PAGE
# --------------------------------------------------

elif page == "Explainability":

    st.title("Demand Explainability")

    st.write(
        "Understand which features influenced the model's "
        "future demand predictions."
    )

    forecast_path = Path(
        "outputs/demand_forecasting/future_forecast.csv"
    )

    if not forecast_path.exists():

        st.warning(
            "Please generate a demand forecast first "
            "before using Explainability."
        )

    else:

        try:

            forecast_df = pd.read_csv(forecast_path)

            forecast_df["date"] = pd.to_datetime(
                forecast_df["date"],
                errors="coerce"
            )

            forecast_df = forecast_df.dropna(
                subset=["date"]
            ).copy()

            if forecast_df.empty:

                st.warning(
                    "No valid future forecast records are available."
                )

            else:

                st.success(
                    "Saved future forecast loaded successfully."
                )

                # ------------------------------------------
                # PRODUCT AND STORE SELECTION
                # ------------------------------------------

                st.subheader("Select Product, Store and Date")

                col1, col2 = st.columns(2)

                with col1:

                    if "product_id" in forecast_df.columns:

                        products = sorted(
                            forecast_df["product_id"]
                            .dropna()
                            .unique()
                            .tolist(),
                            key=str
                        )

                        selected_product = st.selectbox(
                            "Select Product",
                            products,
                            key="explain_product"
                        )

                    else:

                        selected_product = None

                with col2:

                    if "store_id" in forecast_df.columns:

                        stores = sorted(
                            forecast_df["store_id"]
                            .dropna()
                            .unique()
                            .tolist(),
                            key=str
                        )

                        selected_store = st.selectbox(
                            "Select Store",
                            stores,
                            key="explain_store"
                        )

                    else:

                        selected_store = None

                # ------------------------------------------
                # FILTER FORECAST DATA
                # ------------------------------------------

                filtered_df = forecast_df.copy()

                if selected_product is not None:

                    filtered_df = filtered_df[
                        filtered_df["product_id"].astype(str)
                        == str(selected_product)
                    ]

                if selected_store is not None:

                    filtered_df = filtered_df[
                        filtered_df["store_id"].astype(str)
                        == str(selected_store)
                    ]

                if filtered_df.empty:

                    st.warning(
                        "No forecast records found for this product "
                        "and store."
                    )

                else:

                    available_dates = sorted(
                        filtered_df["date"].dt.date.unique()
                    )

                    selected_date = st.selectbox(
                        "Select Forecast Date",
                        available_dates,
                        index=len(available_dates) - 1,
                        key="explain_forecast_date"
                    )

                    # --------------------------------------
                    # EXPLAIN SELECTED FORECAST
                    # --------------------------------------

                    if st.button("Explain Model Prediction"):

                        try:

                            from src.explainability import (
                                explain_selected_prediction
                            )

                            with st.spinner(
                                "Analyzing future prediction using SHAP..."
                            ):

                                result = explain_selected_prediction(
                                    selected_date=selected_date,
                                    product_id=selected_product,
                                    store_id=selected_store
                                )

                            st.success(
                                "Future prediction explanation generated!"
                            )

                            # ----------------------------------
                            # PREDICTION SUMMARY
                            # ----------------------------------

                            st.divider()

                            st.subheader(
                                "Future Demand Prediction Summary"
                            )

                            metric1, metric2 = st.columns(2)

                            metric1.metric(
                                "Predicted Sales",
                                f"{result['predicted_sales']:.2f} units"
                            )

                            metric2.metric(
                                "Event",
                                result["event_name"]
                            )

                            st.write(
                                f"**Forecast Date:** {selected_date}"
                            )

                            st.write(
                                f"**Product:** "
                                f"{selected_product if selected_product is not None else 'All'}"
                            )

                            st.write(
                                f"**Store:** "
                                f"{selected_store if selected_store is not None else 'All'}"
                            )

                            # ----------------------------------
                            # BUSINESS EXPLANATION
                            # ----------------------------------

                            st.divider()

                            st.subheader(
                                "Why Did the Model Predict This Demand?"
                            )

                            explanation_df = (
                                result["explanation"].copy()
                            )

                            feature_meanings = {
                                "lag_7": "Sales from 7 days earlier",
                                "lag_14": "Sales from 14 days earlier",
                                "lag_28": "Sales from 28 days earlier",
                                "rolling_mean_7": (
                                    "Average sales over the previous 7 days"
                                ),
                                "rolling_mean_28": (
                                    "Average sales over the previous 28 days"
                                ),
                                "rolling_std_7": (
                                    "Sales variation over the previous 7 days"
                                ),
                                "rolling_std_28": (
                                    "Sales variation over the previous 28 days"
                                ),
                                "day": "Day of the month",
                                "month": "Month of the year",
                                "year": "Year",
                                "day_of_week": "Day of the week",
                                "week_of_year": "Week of the year",
                                "is_weekend": "Whether the date is a weekend",
                                "has_event": (
                                    "Whether an event is recorded on this date"
                                )
                            }

                            positive = explanation_df[
                                explanation_df["SHAP_Value"] > 0
                            ].head(5)

                            negative = explanation_df[
                                explanation_df["SHAP_Value"] < 0
                            ].head(5)

                            st.write(
                                f"After considering the selected date's "
                                f"features, the model predicted "
                                f"**{result['predicted_sales']:.2f} units**."
                            )

                            st.info(
                                result["event_interpretation"]
                            )

                            col1, col2 = st.columns(2)

                            with col1:

                                st.markdown(
                                    "**Factors increasing predicted demand**"
                                )

                                if positive.empty:

                                    st.write(
                                        "No positive feature contributions."
                                    )

                                for _, row in positive.iterrows():

                                    name = feature_meanings.get(
                                        row["Feature"],
                                        row["Feature"]
                                    )

                                    st.write(
                                        f"- {name}: increased the prediction "
                                        f"by approximately "
                                        f"{row['SHAP_Value']:.3f} units."
                                    )

                            with col2:

                                st.markdown(
                                    "**Factors decreasing predicted demand**"
                                )

                                if negative.empty:

                                    st.write(
                                        "No negative feature contributions."
                                    )

                                for _, row in negative.iterrows():

                                    name = feature_meanings.get(
                                        row["Feature"],
                                        row["Feature"]
                                    )

                                    st.write(
                                        f"- {name}: decreased the prediction "
                                        f"by approximately "
                                        f"{abs(row['SHAP_Value']):.3f} units."
                                    )

                            st.caption(
                                "These are model feature contributions, "
                                "not confirmed real-world causes of demand changes."
                            )

                            # ----------------------------------
                            # SHAP FEATURE TABLE
                            # ----------------------------------

                            st.divider()

                            st.subheader(
                                "Detailed Model Explanation"
                            )

                            st.dataframe(
                                explanation_df[
                                    [
                                        "Feature",
                                        "Feature_Value",
                                        "SHAP_Value",
                                        "Impact"
                                    ]
                                ],
                                use_container_width=True,
                                hide_index=True
                            )

                            # ----------------------------------
                            # SHAP CHART
                            # ----------------------------------

                            st.subheader(
                                "Feature Impact on Prediction"
                            )

                            chart_df = explanation_df[
                                ["Feature", "SHAP_Value"]
                            ].sort_values(
                                "SHAP_Value",
                                ascending=True
                            ).set_index("Feature")

                            st.bar_chart(chart_df)

                            st.caption(
                                "Positive SHAP values increase predicted "
                                "demand. Negative SHAP values decrease "
                                "predicted demand."
                            )

                            # ----------------------------------
                            # EVENT INVESTIGATION
                            # ----------------------------------

                            st.divider()

                            st.subheader("Event Investigation")

                            st.write(
                                "Events recorded for the selected "
                                "future forecast date."
                            )

                            if result["has_event"]:

                                st.success(
                                    "Event information found."
                                )

                                st.write(
                                    f"**Event Name:** {result['event_name']}"
                                )

                                st.write(
                                    f"**Event SHAP Contribution:** "
                                    f"{result['event_contribution']:.4f}"
                                )

                                st.info(
                                    result["event_interpretation"]
                                )

                            else:

                                st.info(
                                    "No event is recorded for this "
                                    "forecast date."
                                )

                            st.caption(
                                "Event information is taken from the "
                                "saved future forecast. SHAP contribution "
                                "indicates the model's learned association, "
                                "not proof of causation."
                            )

                        except Exception as error:

                            st.error(
                                f"Model explanation failed: {error}"
                            )

        except Exception as error:

            st.error(
                f"Unable to load future forecast: {error}"
            )
