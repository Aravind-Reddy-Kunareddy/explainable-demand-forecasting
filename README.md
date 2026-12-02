# Explainable Demand Forecasting Platform

An interactive, machine-learning-based platform for forecasting retail demand and understanding the factors influencing predictions.

The platform supports different retail datasets, performs automated data processing and feature engineering, trains and evaluates forecasting models, generates future demand forecasts, and provides explainability using SHAP.

## Project Overview

Accurate demand forecasting helps businesses make better decisions about inventory management, stock availability, and resource planning.

This project aims to build an end-to-end forecasting platform that combines machine learning with explainable AI to make demand predictions more understandable.

## Key Features

- **Automated Column Detection:** Identifies relevant date, sales quantity, product, store, and other dataset columns.
- **Data Validation:** Checks uploaded datasets for missing values, invalid data, and forecasting requirements.
- **Data Preprocessing:** Cleans and prepares retail data for forecasting.
- **Exploratory Data Analysis:** Generates sales trends, distributions, product comparisons, and other visualizations.
- **Feature Engineering:** Creates time-based and historical sales features.
- **Multiple Forecasting Models:** Supports Seasonal Naive, Random Forest, and LightGBM.
- **Model Evaluation:** Compares models using MAE, RMSE, and WAPE.
- **Automatic Model Selection:** Selects the best-performing model based on validation WAPE.
- **Future Demand Forecasting:** Generates forecasts for upcoming days.
- **Explainable AI:** Uses SHAP to identify and visualize the features influencing model predictions.
- **Interactive Dashboard:** Provides an easy-to-use interface through Streamlit.

## Machine Learning Models

| Model | Purpose |
|---|---|
| Seasonal Naive | Baseline forecasting |
| Random Forest | Machine learning-based demand forecasting |
| LightGBM | Gradient boosting-based demand forecasting |

## Evaluation Metrics

- **MAE (Mean Absolute Error):** Measures the average absolute difference between actual and predicted demand.
- **RMSE (Root Mean Squared Error):** Measures prediction error while penalizing larger errors.
- **WAPE (Weighted Absolute Percentage Error):** Measures total absolute forecasting error relative to actual demand.

The model with the lowest validation WAPE is selected as the best model.

## Explainable AI

The platform integrates SHAP (SHapley Additive exPlanations) to understand model predictions.

It provides:
- SHAP feature importance
- SHAP summary plots
- Individual prediction explanations

These explanations help users understand which features contribute to demand predictions.

## Project Structure

```text
explainable-demand-forecasting/
│
├── app.py
├── requirements.txt
├── README.md
│
├── data/
│   ├── calendar.csv
│   └── generic_retail.csv
│
├── src/
│   ├── calendar_processor.py
│   ├── column_detector.py
│   ├── column_mapper.py
│   ├── data_loader.py
│   ├── data_validator.py
│   ├── demand_explanation.py
│   ├── eda.py
│   ├── event_processor.py
│   ├── explainability.py
│   ├── feature_engineer.py
│   ├── feature_validator.py
│   ├── forecast_data_preparation.py
│   ├── forecast_generator.py
│   ├── forecast_pipeline.py
│   ├── forecast_visualizer.py
│   ├── future_event_manager.py
│   ├── generic_model_trainer.py
│   ├── m5_integrator.py
│   ├── model_trainer.py
│   └── preprocessor.py
│
└── outputs/
    ├── eda_results/
    ├── forecast_data_preparation/
    ├── forecast_generation/
    ├── forecast_pipeline/
    ├── forecast_visualization/
    ├── model_training/
    └── shap_explainability/
```

## Technologies Used

- **Programming Language:** Python
- **Frontend:** Streamlit
- **Data Processing:** Pandas, NumPy
- **Visualization:** Matplotlib, Seaborn, Plotly
- **Machine Learning:** Scikit-learn, LightGBM
- **Explainable AI:** SHAP

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Aravind-Reddy-Kunareddy/explainable-demand-forecasting.git
```

### 2. Navigate to the project directory

```bash
cd explainable-demand-forecasting
```

### 3. Create a virtual environment (recommended)

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the application

```bash
streamlit run app.py
```

The application will open in your browser.

## Dataset

The project supports retail sales datasets containing relevant information such as:

- Date
- Sales quantity
- Product identifier
- Store identifier
- Price
- Calendar and event information

The repository includes sample datasets for demonstration. Larger datasets can be uploaded through the application.

## Project Goals

- Build an end-to-end retail demand forecasting system.
- Support different retail datasets through automated column detection.
- Compare multiple machine learning forecasting approaches.
- Generate future demand predictions.
- Improve prediction transparency using explainable AI.

## Future Enhancements

- Deploy the application on Streamlit Community Cloud.
- Support additional forecasting models.
- Improve forecasting for new and unseen retail datasets.
- Add advanced inventory planning recommendations.

## Author

**Aravind Reddy Kunareddy**

GitHub: [Aravind-Reddy-Kunareddy](https://github.com/Aravind-Reddy-Kunareddy)

---

If you find this project useful, consider giving the repository a ⭐.
