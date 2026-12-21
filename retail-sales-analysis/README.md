# Retail Sales Analysis and Prediction Using Machine Learning

An end-to-end, beginner-friendly Data Science web application built with **Python**, **Streamlit**, and **Scikit-learn**. It lets you upload any retail sales CSV dataset (or explore the included multi-year sample dataset), clean missing values and duplicates, uncover trends through interactive visualizations, and forecast future sales using **Random Forest Regression**.

---

## Key Features

1. **Dataset Upload & Data Cleaning**
   - Upload any custom retail sales CSV file or use the built-in `data.csv` sample dataset.
   - Automatic column detection + manual column mapping for custom CSV schemas.
   - Detects and handles **missing values** (Smart Fill using Sales reconstruction + Median/Mode, Drop Rows, or Fill Zero) and **duplicate rows**.
   - Searchable raw/cleaned data preview and one-click cleaned CSV download.

2. **Exploratory Data Analysis (EDA)**
   - Dynamic KPIs: **Total Revenue**, **Total Orders**, **Average Order Value (AOV)**, **Best-Selling Product**, **Top Category**, **Top Region**, **Profit Margin**, and **YoY Growth**.
   - Monthly, yearly, weekday, and seasonal sales analysis with interactive Year, Region, Category, and Date Range filters.

3. **Interactive & Statistical Visualizations**
   - **Plotly** interactive charts: monthly sales trend with 3-month moving average, yearly comparison bar chart, product-wise sales bar chart, category donut/pie & bar charts, region-wise performance & grouped breakdown.
   - **Matplotlib & Seaborn** statistical plots: sales distribution histogram with KDE, category sales boxplot, Region × Category revenue heatmap, and numeric feature correlation matrix.

4. **Machine Learning Sales Prediction**
   - **Random Forest Regression** (`scikit-learn`) combined with a **deseasonalized linear trend baseline** (fit strictly on training data) so the ensemble extrapolates multi-year growth cleanly.
   - Engineered calendar/seasonality features (`month`, `quarter`, cyclical sine/cosine encodings, `is_q4`, `is_holiday_peak`) and adaptive detrended lag/rolling features.
   - Chronological train/test split (prevents future data leakage).
   - Interactive controls for aggregation frequency (**Weekly / Monthly / Daily**), forecast horizon, test split, number of trees, and max depth.
   - Evaluation metrics: **R² Score**, **MAE**, **RMSE**, and **MAPE (%)**.
   - Visualizes **Actual vs Predicted Sales**, **Future Sales Forecast** with tree-level uncertainty bands (10th–90th percentile), **Feature Importance**, and **Parity Plot**, plus downloadable forecast CSV.

5. **Dynamic Insights & Conclusions**
   - Automatically generates data-backed business insights and actionable recommendations directly from the uploaded dataset and ML forecast (zero hardcoded values).
   - Downloadable executive summary `.txt` report.

---

## Tech Stack

- **Language:** Python 3.9+
- **Web Framework:** Streamlit
- **Data Processing:** Pandas, NumPy
- **Visualization:** Plotly, Matplotlib, Seaborn
- **Machine Learning:** Scikit-learn (`RandomForestRegressor`)

---

## Project Structure

```text
retail-sales-analysis/
├── app.py              # Main Streamlit dashboard & UI navigation
├── data_analysis.py    # Data generation, loading, cleaning, KPIs, EDA & insights
├── model.py            # Random Forest feature engineering, training & forecasting
├── data.csv            # Sample multi-year retail sales dataset (2023–2025)
├── requirements.txt    # Python dependencies for local run & cloud deployment
└── README.md           # Project documentation & deployment guide
```

---

## Sample Dataset Schema (`data.csv`)

The included sample dataset contains 3 full years (`2023–2025`) of realistic retail transactions across 4 regions, 4 categories, 20 products, and 3 customer segments — including intentional missing values and duplicate rows so you can demonstrate the data cleaning workflow right away.

| Column | Description |
| :--- | :--- |
| `Order ID` | Unique order identifier (supports multi-item orders) |
| `Order Date` | Transaction date (`YYYY-MM-DD`) |
| `Customer Segment` | `Consumer`, `Corporate`, or `Home Office` |
| `Region` | `North`, `South`, `East`, or `West` |
| `Category` | `Electronics`, `Furniture`, `Clothing`, or `Home & Kitchen` |
| `Product` | Product name |
| `Quantity` | Units purchased |
| `Unit Price` | Price per unit (USD) |
| `Discount` | Discount rate (`0.00` to `0.25`) |
| `Sales` | Net revenue (`Quantity × Unit Price × (1 - Discount)`) |
| `Profit` | Estimated profit per line item |

---

## How to Run Locally

1. **Clone or download** this project folder and open a terminal inside it:
   ```bash
   cd retail-sales-analysis
   ```

2. **(Optional) Create and activate a virtual environment:**
   ```bash
   python -m venv venv
   # Windows
   venv\Scripts\activate
   # macOS / Linux
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Launch the Streamlit app:**
   ```bash
   streamlit run app.py
   ```

5. Open the local URL shown in your terminal (usually `http://localhost:8501`).

---

## Deploying to Streamlit Community Cloud

1. Push this project folder (`app.py`, `data_analysis.py`, `model.py`, `data.csv`, `requirements.txt`, `README.md`) to a **GitHub** repository.
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **New app** and select your repository, branch (`main`), and main file path (`app.py`).
4. Click **Deploy** — Streamlit Cloud will automatically install `requirements.txt` and launch your live dashboard.

---

## Machine Learning Approach Summary

| Step | Details |
| :--- | :--- |
| **Target Variable** | Aggregated `Sales` (Weekly, Monthly, or Daily) |
| **Features** | `time_idx`, `year`, `month`, `quarter`, `month_sin`, `month_cos`, `is_q4`, lag sales, rolling means (+ day-of-week / week-of-year features when applicable) |
| **Algorithm** | Deseasonalized linear trend baseline + `RandomForestRegressor` (ensemble of decision trees) |
| **Validation** | Chronological Train/Test Split (no random shuffling) |
| **Metrics** | `R² Score`, `MAE`, `RMSE`, `MAPE` |
| **Forecasting** | Recursive multi-step predictions with 10th–90th percentile uncertainty bands |

---

## Future Enhancements

- Compare Random Forest against Gradient Boosting / XGBoost / SARIMA / Prophet.
- Add category-level and store-level individual forecasting.
- Incorporate promotional calendar and holiday flags for higher peak-season accuracy.
- Integrate customer RFM segmentation and churn indicators.
