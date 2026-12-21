"""
data_analysis.py
----------------
Data loading, sample dataset generation, column auto-detection, data cleaning,
KPI calculation, exploratory aggregations, and dynamic business insights
for the Retail Sales Analysis and Prediction project.
"""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any, BinaryIO, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd


# Default catalog used when generating realistic sample retail data
PRODUCT_CATALOG: Dict[str, List[Tuple[str, float, float]]] = {
    # Category: [(Product Name, Base Unit Price, Profit Margin Rate), ...]
    "Electronics": [
        ("Wireless Headphones", 129.99, 0.28),
        ("Smart Watch", 219.99, 0.25),
        ("Bluetooth Speaker", 79.99, 0.30),
        ("Mechanical Keyboard", 109.99, 0.32),
        ("Laptop Stand", 49.99, 0.38),
    ],
    "Furniture": [
        ("Ergonomic Office Chair", 329.99, 0.22),
        ("Standing Desk", 489.99, 0.20),
        ("Wooden Coffee Table", 249.99, 0.24),
        ("Bookshelf", 159.99, 0.26),
        ("LED Desk Lamp", 54.99, 0.36),
    ],
    "Clothing": [
        ("Running Shoes", 119.99, 0.34),
        ("Denim Jacket", 89.99, 0.36),
        ("Formal Blazer", 179.99, 0.31),
        ("Cotton Hoodie", 64.99, 0.40),
        ("Sports Cap", 24.99, 0.45),
    ],
    "Home & Kitchen": [
        ("Espresso Maker", 299.99, 0.24),
        ("Air Fryer", 149.99, 0.27),
        ("Vacuum Cleaner", 229.99, 0.23),
        ("Non-Stick Cookware Set", 139.99, 0.29),
        ("Electric Kettle", 44.99, 0.35),
    ],
}

REGIONS = ["North", "South", "East", "West"]
REGION_WEIGHTS = [0.28, 0.25, 0.22, 0.25]
SEGMENTS = ["Consumer", "Corporate", "Home Office"]
SEGMENT_WEIGHTS = [0.52, 0.30, 0.18]
DISCOUNT_OPTIONS = [0.0, 0.0, 0.0, 0.05, 0.10, 0.15, 0.20]

# Monthly seasonality multiplier (Jan..Dec) — clear Q4 holiday peak & mild summer lift
MONTHLY_SEASONALITY = {
    1: 0.78,
    2: 0.80,
    3: 0.92,
    4: 0.95,
    5: 1.04,
    6: 1.06,
    7: 1.02,
    8: 0.98,
    9: 1.03,
    10: 1.15,
    11: 1.38,
    12: 1.52,
}

CATEGORY_SEASON_WEIGHTS = {
    "Electronics": 0.30,
    "Furniture": 0.20,
    "Clothing": 0.26,
    "Home & Kitchen": 0.24,
}


def generate_sample_dataset(
    n_rows: int = 3600,
    seed: int = 42,
    include_noise: bool = True,
    start_date: str = "2023-01-01",
    end_date: str = "2025-12-31",
) -> pd.DataFrame:
    """Generate a realistic multi-year retail sales dataset.

    Includes seasonality, multi-year growth trend, weekend lift, multi-item orders,
    and optionally a small number of missing values and duplicate rows to demonstrate
    the data-cleaning pipeline.
    """
    rng = np.random.default_rng(seed)
    all_dates = pd.date_range(start=start_date, end=end_date, freq="D")

    # Build daily sampling weights combining seasonality, growth trend, and weekend lift
    day_weights = []
    start_year = all_dates[0].year
    for d in all_dates:
        year_growth = 1.0 + 0.12 * (d.year - start_year)
        season = MONTHLY_SEASONALITY[d.month]
        weekend_lift = 1.16 if d.day_of_week >= 5 else 1.0
        day_weights.append(year_growth * season * weekend_lift)
    day_weights = np.array(day_weights, dtype=float)
    day_weights /= day_weights.sum()

    # Create multi-item orders (average ~1.35 items per order)
    approx_orders = max(1, int(n_rows / 1.35))
    order_dates = rng.choice(all_dates, size=approx_orders, p=day_weights)
    order_dates = np.sort(order_dates)

    categories = list(PRODUCT_CATALOG.keys())
    cat_probs = [CATEGORY_SEASON_WEIGHTS[c] for c in categories]

    records: List[Dict[str, Any]] = []
    order_counter = 10001

    for order_dt in order_dates:
        if len(records) >= n_rows:
            break
        dt = pd.Timestamp(order_dt)
        order_id = f"ORD-{dt.year}-{order_counter}"
        order_counter += 1

        region = str(rng.choice(REGIONS, p=REGION_WEIGHTS))
        segment = str(rng.choice(SEGMENTS, p=SEGMENT_WEIGHTS))
        n_items = int(rng.choice([1, 2, 3], p=[0.70, 0.24, 0.06]))
        chosen_products = set()

        for _ in range(n_items):
            if len(records) >= n_rows:
                break
            category = str(rng.choice(categories, p=cat_probs))
            products = PRODUCT_CATALOG[category]
            prod_idx = int(rng.integers(0, len(products)))
            product_name, base_price, base_margin = products[prod_idx]

            # Avoid duplicating the exact same product inside one order
            if product_name in chosen_products:
                prod_idx = (prod_idx + 1) % len(products)
                product_name, base_price, base_margin = products[prod_idx]
            chosen_products.add(product_name)

            # Quantity slightly higher for Corporate / Home Office and cheaper items
            if base_price < 80:
                qty = int(rng.integers(1, 6))
            elif base_price < 200:
                qty = int(rng.integers(1, 4))
            else:
                qty = int(rng.integers(1, 3))

            if segment == "Corporate" and rng.random() < 0.35:
                qty += 1

            # Mild year-over-year price inflation + small random variation
            year_price_factor = 1.0 + 0.03 * (dt.year - start_year)
            unit_price = round(base_price * year_price_factor * rng.uniform(0.96, 1.04), 2)

            # Slight extra discounting during Q4 holiday sales
            if dt.month in (11, 12):
                discount = float(rng.choice([0.0, 0.05, 0.10, 0.15, 0.20, 0.25], p=[0.20, 0.15, 0.25, 0.20, 0.15, 0.05]))
            else:
                discount = float(rng.choice(DISCOUNT_OPTIONS))

            gross_sales = qty * unit_price
            sales = round(gross_sales * (1.0 - discount), 2)

            # Realistic profit factoring discount erosion and mild noise
            effective_margin = base_margin - (discount * 0.65) + rng.normal(0.0, 0.025)
            effective_margin = max(-0.08, effective_margin)
            profit = round(sales * effective_margin, 2)

            records.append(
                {
                    "Order ID": order_id,
                    "Order Date": dt.strftime("%Y-%m-%d"),
                    "Customer Segment": segment,
                    "Region": region,
                    "Category": category,
                    "Product": product_name,
                    "Quantity": qty,
                    "Unit Price": unit_price,
                    "Discount": discount,
                    "Sales": sales,
                    "Profit": profit,
                }
            )

    df = pd.DataFrame(records)

    if include_noise and len(df) >= 50:
        # Inject a small, realistic set of missing values for data-cleaning demonstration
        na_plan = {
            "Region": 4,
            "Customer Segment": 3,
            "Discount": 4,
            "Unit Price": 2,
            "Sales": 3,
        }
        used_indices = set()
        for col, count in na_plan.items():
            candidates = [i for i in range(len(df)) if i not in used_indices]
            chosen = rng.choice(candidates, size=count, replace=False)
            for idx in chosen:
                df.loc[int(idx), col] = np.nan
                used_indices.add(int(idx))

        # Inject 8 duplicate rows
        dup_indices = rng.choice(df.index, size=8, replace=False)
        dup_rows = df.loc[dup_indices].copy()
        df = pd.concat([df, dup_rows], ignore_index=True)

    return df


def ensure_sample_csv(csv_path: Union[str, Path] = "data.csv") -> Path:
    """Ensure sample data.csv exists; generate it if missing."""
    path = Path(csv_path)
    if not path.exists():
        sample_df = generate_sample_dataset(n_rows=3600, seed=42, include_noise=True)
        sample_df.to_csv(path, index=False)
    return path


def load_dataset(source: Union[str, Path, BinaryIO, BytesIO]) -> pd.DataFrame:
    """Load a CSV dataset safely with encoding fallbacks."""
    encodings = ["utf-8", "utf-8-sig", "latin-1", "cp1252"]
    last_err: Optional[Exception] = None

    for enc in encodings:
        try:
            if hasattr(source, "seek"):
                source.seek(0)
            df = pd.read_csv(source, encoding=enc)
            if df.empty:
                raise ValueError("The uploaded CSV file is empty.")
            # Clean leading/trailing whitespace from column names
            df.columns = [str(c).strip() for c in df.columns]
            return df
        except UnicodeDecodeError as err:
            last_err = err
            continue

    raise ValueError(f"Could not decode CSV file. Please save it as UTF-8. Details: {last_err}")


def detect_columns(df: pd.DataFrame) -> Dict[str, Optional[str]]:
    """Automatically detect common retail dataset column names."""
    cols = list(df.columns)
    lower_map = {c.lower().replace("_", " ").strip(): c for c in cols}

    def find_match(keywords: List[str], exact_first: Optional[List[str]] = None) -> Optional[str]:
        if exact_first:
            for key in exact_first:
                if key in lower_map:
                    return lower_map[key]
        for kw in keywords:
            for norm_col, orig_col in lower_map.items():
                if kw in norm_col:
                    return orig_col
        return None

    return {
        "date": find_match(
            ["order date", "sale date", "invoice date", "transaction date", "date"],
            exact_first=["order date", "date", "sale date", "invoice date"],
        ),
        "sales": find_match(
            ["total sales", "sales", "revenue", "amount", "total amount", "net sales", "turnover"],
            exact_first=["sales", "revenue", "total sales", "amount", "total"],
        ),
        "order_id": find_match(
            ["order id", "invoice no", "invoice id", "transaction id", "receipt id", "order number"],
            exact_first=["order id", "invoice no", "invoice id", "transaction id"],
        ),
        "product": find_match(
            ["product name", "product", "item name", "item", "sku", "sub category", "description"],
            exact_first=["product", "product name", "item", "item name", "sub-category"],
        ),
        "category": find_match(
            ["category", "department", "product line", "group", "type"],
            exact_first=["category", "product line", "department"],
        ),
        "region": find_match(
            ["region", "market", "territory", "area", "zone", "state", "city", "country", "location", "branch"],
            exact_first=["region", "market", "country", "state", "city"],
        ),
        "quantity": find_match(
            ["quantity", "qty", "units", "count"],
            exact_first=["quantity", "qty", "units"],
        ),
        "unit_price": find_match(
            ["unit price", "price", "rate"],
            exact_first=["unit price", "price"],
        ),
        "discount": find_match(
            ["discount", "disc"],
            exact_first=["discount"],
        ),
        "profit": find_match(
            ["profit", "margin", "net income", "earnings"],
            exact_first=["profit", "net profit"],
        ),
        "segment": find_match(
            ["customer segment", "segment", "customer type", "channel"],
            exact_first=["customer segment", "segment", "customer type"],
        ),
    }


def inspect_data_quality(df: pd.DataFrame) -> Dict[str, Any]:
    """Return a structured summary of missing values, duplicates, and column types."""
    missing_series = df.isna().sum()
    missing_df = pd.DataFrame(
        {
            "Column": missing_series.index,
            "Data Type": [str(df[c].dtype) for c in missing_series.index],
            "Missing Count": missing_series.values,
            "Missing (%)": np.round((missing_series.values / max(len(df), 1)) * 100, 2),
            "Unique Values": [int(df[c].nunique(dropna=True)) for c in missing_series.index],
        }
    )
    return {
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "total_missing": int(missing_series.sum()),
        "rows_with_missing": int(df.isna().any(axis=1).sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "missing_table": missing_df,
    }


def clean_dataset(
    df: pd.DataFrame,
    drop_duplicates: bool = True,
    missing_strategy: str = "Smart Fill (Median / Mode)",
    remove_non_positive_sales: bool = True,
    col_map: Optional[Dict[str, Optional[str]]] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Clean missing values, duplicate rows, dates, and numeric fields.

    Returns (cleaned_dataframe, report_dict).
    """
    cleaned = df.copy()
    detected = col_map if col_map is not None else detect_columns(cleaned)

    rows_before = int(len(cleaned))
    missing_before = int(cleaned.isna().sum().sum())
    duplicates_before = int(cleaned.duplicated().sum())

    # Trim whitespace from string/object columns
    for col in cleaned.select_dtypes(include=["object", "string"]).columns:
        cleaned[col] = cleaned[col].map(lambda v: v.strip() if isinstance(v, str) else v)
        cleaned[col] = cleaned[col].replace({"": np.nan, "NA": np.nan, "N/A": np.nan, "null": np.nan, "None": np.nan})

    # Convert numeric mapped columns cleanly
    for key in ("sales", "quantity", "unit_price", "discount", "profit"):
        col = detected.get(key)
        if col and col in cleaned.columns:
            # Strip currency symbols and commas if stored as strings
            if cleaned[col].dtype == object or str(cleaned[col].dtype) == "string":
                cleaned[col] = (
                    cleaned[col]
                    .astype(str)
                    .str.replace(r"[$,€£₹,]", "", regex=True)
                    .str.strip()
                )
            cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    # Parse date column if mapped
    date_col = detected.get("date")
    invalid_dates_removed = 0
    if date_col and date_col in cleaned.columns:
        cleaned[date_col] = pd.to_datetime(cleaned[date_col], errors="coerce", format="mixed")

    # Drop exact duplicates
    duplicates_removed = 0
    if drop_duplicates:
        before_dup = len(cleaned)
        cleaned = cleaned.drop_duplicates().reset_index(drop=True)
        duplicates_removed = before_dup - len(cleaned)

    # Smart reconstruction of missing Sales from Quantity * Unit Price * (1 - Discount)
    reconstructed_sales = 0
    sales_col = detected.get("sales")
    qty_col = detected.get("quantity")
    price_col = detected.get("unit_price")
    disc_col = detected.get("discount")

    if (
        missing_strategy == "Smart Fill (Median / Mode)"
        and sales_col
        and sales_col in cleaned.columns
        and qty_col
        and qty_col in cleaned.columns
        and price_col
        and price_col in cleaned.columns
    ):
        missing_mask = cleaned[sales_col].isna() & cleaned[qty_col].notna() & cleaned[price_col].notna()
        if missing_mask.any():
            disc_vals = cleaned.loc[missing_mask, disc_col].fillna(0.0) if (disc_col and disc_col in cleaned.columns) else 0.0
            cleaned.loc[missing_mask, sales_col] = (
                cleaned.loc[missing_mask, qty_col]
                * cleaned.loc[missing_mask, price_col]
                * (1.0 - disc_vals)
            ).round(2)
            reconstructed_sales = int(missing_mask.sum())

    # Apply chosen missing value strategy
    rows_dropped_na = 0
    if missing_strategy == "Drop Rows with Missing Values":
        before_na = len(cleaned)
        cleaned = cleaned.dropna().reset_index(drop=True)
        rows_dropped_na = before_na - len(cleaned)
    else:
        # Always drop rows where the mapped Date column could not be parsed
        if date_col and date_col in cleaned.columns:
            before_dt = len(cleaned)
            cleaned = cleaned.dropna(subset=[date_col]).reset_index(drop=True)
            invalid_dates_removed = before_dt - len(cleaned)

        for col in cleaned.columns:
            if col == date_col:
                continue
            if cleaned[col].isna().sum() == 0:
                continue
            if pd.api.types.is_numeric_dtype(cleaned[col]):
                if missing_strategy == "Fill Numeric with Zero":
                    fill_val = 0.0
                else:
                    # Discount defaults cleanly to 0; other numeric cols use median
                    if col == disc_col:
                        fill_val = 0.0
                    else:
                        median_val = cleaned[col].median()
                        fill_val = float(median_val) if pd.notna(median_val) else 0.0
                cleaned[col] = cleaned[col].fillna(fill_val)
            else:
                mode_series = cleaned[col].mode(dropna=True)
                fill_val = mode_series.iloc[0] if not mode_series.empty else "Unknown"
                cleaned[col] = cleaned[col].fillna(fill_val)

    # Optionally remove non-positive sales records (refund glitches / blank sales)
    non_positive_removed = 0
    if remove_non_positive_sales and sales_col and sales_col in cleaned.columns:
        before_pos = len(cleaned)
        cleaned = cleaned[cleaned[sales_col] > 0].reset_index(drop=True)
        non_positive_removed = before_pos - len(cleaned)

    # Ensure Order ID / text missing values after Drop strategy are clean
    report = {
        "rows_before": rows_before,
        "rows_after": int(len(cleaned)),
        "missing_before": missing_before,
        "missing_after": int(cleaned.isna().sum().sum()),
        "duplicates_before": duplicates_before,
        "duplicates_removed": int(duplicates_removed),
        "reconstructed_sales": reconstructed_sales,
        "invalid_dates_removed": int(invalid_dates_removed),
        "rows_dropped_na": int(rows_dropped_na),
        "non_positive_removed": int(non_positive_removed),
        "strategy": missing_strategy,
    }
    return cleaned, report


def standardize_dataframe(df: pd.DataFrame, col_map: Dict[str, Optional[str]]) -> pd.DataFrame:
    """Create canonical internal analysis columns prefixed with `_`.

    This lets every downstream KPI, chart, and ML function work seamlessly
    on both the default dataset and any user-uploaded retail CSV.
    """
    std = df.copy()

    sales_col = col_map.get("sales")
    if not sales_col or sales_col not in std.columns:
        raise ValueError("A numeric 'Sales' column must be mapped to perform analysis.")
    std["_sales"] = pd.to_numeric(std[sales_col], errors="coerce").fillna(0.0)

    date_col = col_map.get("date")
    if date_col and date_col in std.columns:
        std["_date"] = pd.to_datetime(std[date_col], errors="coerce", format="mixed")
        std["_year"] = std["_date"].dt.year
        std["_month"] = std["_date"].dt.month
        std["_month_name"] = std["_date"].dt.strftime("%b")
        std["_year_month"] = std["_date"].dt.strftime("%Y-%m")
        std["_quarter"] = "Q" + std["_date"].dt.quarter.astype("Int64").astype(str)
        std["_day_of_week"] = std["_date"].dt.day_name()
        std["_has_date"] = std["_date"].notna().any()
    else:
        std["_date"] = pd.NaT
        std["_year"] = np.nan
        std["_month"] = np.nan
        std["_month_name"] = "Unknown"
        std["_year_month"] = "Unknown"
        std["_quarter"] = "Unknown"
        std["_day_of_week"] = "Unknown"
        std["_has_date"] = False

    order_col = col_map.get("order_id")
    if order_col and order_col in std.columns:
        std["_order_id"] = std[order_col].astype(str)
    else:
        std["_order_id"] = [f"ROW-{i+1}" for i in range(len(std))]

    for internal, key, fallback in [
        ("_product", "product", "Unspecified Product"),
        ("_category", "category", "Uncategorized"),
        ("_region", "region", "All Regions"),
        ("_segment", "segment", "General"),
    ]:
        src = col_map.get(key)
        if src and src in std.columns:
            std[internal] = std[src].astype(str).fillna(fallback)
        else:
            std[internal] = fallback

    qty_col = col_map.get("quantity")
    if qty_col and qty_col in std.columns:
        std["_quantity"] = pd.to_numeric(std[qty_col], errors="coerce").fillna(1.0)
    else:
        std["_quantity"] = 1.0

    profit_col = col_map.get("profit")
    if profit_col and profit_col in std.columns:
        std["_profit"] = pd.to_numeric(std[profit_col], errors="coerce")
        std["_has_profit"] = True
    else:
        std["_profit"] = np.nan
        std["_has_profit"] = False

    disc_col = col_map.get("discount")
    if disc_col and disc_col in std.columns:
        std["_discount"] = pd.to_numeric(std[disc_col], errors="coerce").fillna(0.0)
    else:
        std["_discount"] = np.nan

    return std


def calculate_kpis(std_df: pd.DataFrame) -> Dict[str, Any]:
    """Calculate core retail KPIs dynamically from the standardized dataframe."""
    if std_df.empty:
        return {
            "total_sales": 0.0,
            "total_orders": 0,
            "total_items": 0,
            "total_quantity": 0.0,
            "avg_order_value": 0.0,
            "avg_item_sale": 0.0,
            "total_profit": None,
            "profit_margin": None,
            "best_product": "N/A",
            "best_product_sales": 0.0,
            "best_product_qty": 0.0,
            "top_category": "N/A",
            "top_category_sales": 0.0,
            "top_region": "N/A",
            "top_region_sales": 0.0,
            "yoy_growth": None,
            "date_min": None,
            "date_max": None,
        }

    total_sales = float(std_df["_sales"].sum())
    total_orders = int(std_df["_order_id"].nunique())
    total_items = int(len(std_df))
    total_quantity = float(std_df["_quantity"].sum())
    avg_order_value = total_sales / total_orders if total_orders > 0 else 0.0
    avg_item_sale = float(std_df["_sales"].mean())

    total_profit = None
    profit_margin = None
    if bool(std_df["_has_profit"].any()) and std_df["_profit"].notna().any():
        total_profit = float(std_df["_profit"].sum())
        profit_margin = (total_profit / total_sales * 100.0) if total_sales > 0 else 0.0

    prod_sales = std_df.groupby("_product", observed=False)["_sales"].sum().sort_values(ascending=False)
    prod_qty = std_df.groupby("_product", observed=False)["_quantity"].sum().sort_values(ascending=False)
    best_product = str(prod_sales.index[0]) if not prod_sales.empty else "N/A"
    best_product_sales = float(prod_sales.iloc[0]) if not prod_sales.empty else 0.0
    best_product_qty = float(prod_qty.get(best_product, 0.0))

    cat_sales = std_df.groupby("_category", observed=False)["_sales"].sum().sort_values(ascending=False)
    top_category = str(cat_sales.index[0]) if not cat_sales.empty else "N/A"
    top_category_sales = float(cat_sales.iloc[0]) if not cat_sales.empty else 0.0

    reg_sales = std_df.groupby("_region", observed=False)["_sales"].sum().sort_values(ascending=False)
    top_region = str(reg_sales.index[0]) if not reg_sales.empty else "N/A"
    top_region_sales = float(reg_sales.iloc[0]) if not reg_sales.empty else 0.0

    # Calculate YoY growth across last two full/available years
    yoy_growth = None
    date_min = None
    date_max = None
    valid_dates = std_df["_date"].dropna()
    if not valid_dates.empty:
        date_min = valid_dates.min()
        date_max = valid_dates.max()
        yearly = std_df.dropna(subset=["_year"]).groupby("_year", observed=False)["_sales"].sum().sort_index()
        if len(yearly) >= 2 and float(yearly.iloc[-2]) > 0:
            yoy_growth = (float(yearly.iloc[-1]) - float(yearly.iloc[-2])) / float(yearly.iloc[-2]) * 100.0

    return {
        "total_sales": total_sales,
        "total_orders": total_orders,
        "total_items": total_items,
        "total_quantity": total_quantity,
        "avg_order_value": avg_order_value,
        "avg_item_sale": avg_item_sale,
        "total_profit": total_profit,
        "profit_margin": profit_margin,
        "best_product": best_product,
        "best_product_sales": best_product_sales,
        "best_product_qty": best_product_qty,
        "top_category": top_category,
        "top_category_sales": top_category_sales,
        "top_region": top_region,
        "top_region_sales": top_region_sales,
        "yoy_growth": yoy_growth,
        "date_min": date_min,
        "date_max": date_max,
    }


def get_monthly_sales(std_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate sales, orders, quantity, and profit by Year-Month."""
    valid = std_df.dropna(subset=["_date"]).copy()
    if valid.empty:
        return pd.DataFrame(columns=["Year-Month", "Date", "Sales", "Orders", "Quantity", "Profit", "MoM Growth (%)"])

    agg_spec: Dict[str, Any] = {
        "Sales": ("_sales", "sum"),
        "Orders": ("_order_id", "nunique"),
        "Quantity": ("_quantity", "sum"),
    }
    if bool(valid["_has_profit"].any()):
        agg_spec["Profit"] = ("_profit", "sum")

    monthly = valid.groupby("_year_month", observed=False).agg(**agg_spec).reset_index()
    monthly = monthly.rename(columns={"_year_month": "Year-Month"})
    monthly["Date"] = pd.to_datetime(monthly["Year-Month"] + "-01")
    monthly = monthly.sort_values("Date").reset_index(drop=True)
    monthly["MoM Growth (%)"] = monthly["Sales"].pct_change() * 100.0
    monthly["Rolling 3M Avg"] = monthly["Sales"].rolling(window=3, min_periods=1).mean()
    return monthly


def get_yearly_sales(std_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate sales, orders, and YoY growth by Year."""
    valid = std_df.dropna(subset=["_year"]).copy()
    if valid.empty:
        return pd.DataFrame(columns=["Year", "Sales", "Orders", "Quantity", "AOV", "YoY Growth (%)"])

    valid["_year"] = valid["_year"].astype(int)
    agg_spec: Dict[str, Any] = {
        "Sales": ("_sales", "sum"),
        "Orders": ("_order_id", "nunique"),
        "Quantity": ("_quantity", "sum"),
    }
    if bool(valid["_has_profit"].any()):
        agg_spec["Profit"] = ("_profit", "sum")

    yearly = valid.groupby("_year", observed=False).agg(**agg_spec).reset_index().rename(columns={"_year": "Year"})
    yearly = yearly.sort_values("Year").reset_index(drop=True)
    yearly["AOV"] = yearly["Sales"] / yearly["Orders"].replace(0, np.nan)
    yearly["YoY Growth (%)"] = yearly["Sales"].pct_change() * 100.0
    yearly["Year Label"] = yearly["Year"].astype(str)
    return yearly


def get_product_sales(std_df: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    """Return top N products ranked by total revenue."""
    if std_df.empty:
        return pd.DataFrame(columns=["Product", "Category", "Sales", "Quantity", "Orders", "Share (%)"])

    agg_spec: Dict[str, Any] = {
        "Sales": ("_sales", "sum"),
        "Quantity": ("_quantity", "sum"),
        "Orders": ("_order_id", "nunique"),
        "Category": ("_category", "first"),
    }
    if bool(std_df["_has_profit"].any()):
        agg_spec["Profit"] = ("_profit", "sum")

    prod = std_df.groupby("_product", observed=False).agg(**agg_spec).reset_index()
    prod = prod.rename(columns={"_product": "Product"})
    total = float(prod["Sales"].sum())
    prod["Share (%)"] = (prod["Sales"] / total * 100.0) if total > 0 else 0.0
    prod = prod.sort_values("Sales", ascending=False).head(top_n).reset_index(drop=True)
    return prod


def get_category_sales(std_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate sales performance by category."""
    if std_df.empty:
        return pd.DataFrame(columns=["Category", "Sales", "Quantity", "Orders", "Share (%)"])

    agg_spec: Dict[str, Any] = {
        "Sales": ("_sales", "sum"),
        "Quantity": ("_quantity", "sum"),
        "Orders": ("_order_id", "nunique"),
    }
    if bool(std_df["_has_profit"].any()):
        agg_spec["Profit"] = ("_profit", "sum")

    cat = std_df.groupby("_category", observed=False).agg(**agg_spec).reset_index()
    cat = cat.rename(columns={"_category": "Category"})
    total = float(cat["Sales"].sum())
    cat["Share (%)"] = (cat["Sales"] / total * 100.0) if total > 0 else 0.0
    cat = cat.sort_values("Sales", ascending=False).reset_index(drop=True)
    return cat


def get_region_sales(std_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate sales performance by region."""
    if std_df.empty:
        return pd.DataFrame(columns=["Region", "Sales", "Quantity", "Orders", "Share (%)"])

    agg_spec: Dict[str, Any] = {
        "Sales": ("_sales", "sum"),
        "Quantity": ("_quantity", "sum"),
        "Orders": ("_order_id", "nunique"),
    }
    if bool(std_df["_has_profit"].any()):
        agg_spec["Profit"] = ("_profit", "sum")

    reg = std_df.groupby("_region", observed=False).agg(**agg_spec).reset_index()
    reg = reg.rename(columns={"_region": "Region"})
    total = float(reg["Sales"].sum())
    reg["Share (%)"] = (reg["Sales"] / total * 100.0) if total > 0 else 0.0
    reg = reg.sort_values("Sales", ascending=False).reset_index(drop=True)
    return reg


def get_region_category_sales(std_df: pd.DataFrame) -> pd.DataFrame:
    """Return Region × Category sales table for grouped bars and heatmaps."""
    if std_df.empty:
        return pd.DataFrame(columns=["Region", "Category", "Sales"])
    grouped = (
        std_df.groupby(["_region", "_category"], observed=False)["_sales"]
        .sum()
        .reset_index()
        .rename(columns={"_region": "Region", "_category": "Category", "_sales": "Sales"})
    )
    return grouped


def get_weekday_sales(std_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate total and average daily sales by day of week."""
    valid = std_df.dropna(subset=["_date"]).copy()
    if valid.empty:
        return pd.DataFrame(columns=["Day", "Sales", "Orders"])

    day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    daily = valid.groupby("_day_of_week", observed=False).agg(
        Sales=("_sales", "sum"),
        Orders=("_order_id", "nunique"),
    ).reset_index().rename(columns={"_day_of_week": "Day"})
    daily["_order"] = daily["Day"].map({d: i for i, d in enumerate(day_order)})
    daily = daily.sort_values("_order").drop(columns=["_order"]).reset_index(drop=True)
    return daily


def get_seasonality_profile(std_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate average sales by calendar month (Jan–Dec) to reveal seasonality."""
    valid = std_df.dropna(subset=["_date"]).copy()
    if valid.empty:
        return pd.DataFrame(columns=["Month", "Avg Monthly Sales", "Total Sales"])

    monthly_totals = (
        valid.groupby(["_year", "_month"], observed=False)["_sales"]
        .sum()
        .reset_index()
    )
    profile = (
        monthly_totals.groupby("_month", observed=False)["_sales"]
        .agg(Avg_Sales="mean", Total_Sales="sum")
        .reset_index()
    )
    month_names = {
        1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun",
        7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec",
    }
    profile["Month"] = profile["_month"].map(month_names)
    profile = profile.sort_values("_month").rename(
        columns={"Avg_Sales": "Avg Monthly Sales", "Total_Sales": "Total Sales"}
    )
    return profile[["Month", "Avg Monthly Sales", "Total Sales"]].reset_index(drop=True)


def generate_business_insights(
    std_df: pd.DataFrame,
    kpis: Dict[str, Any],
    model_metrics: Optional[Dict[str, float]] = None,
    forecast_df: Optional[pd.DataFrame] = None,
) -> List[Dict[str, str]]:
    """Generate dynamic, data-backed business insights and actionable recommendations."""
    insights: List[Dict[str, str]] = []
    if std_df.empty or kpis["total_sales"] <= 0:
        return [
            {
                "category": "Data Status",
                "title": "No sales records available",
                "detail": "Upload a valid retail CSV dataset or adjust your active filters to generate insights.",
                "action": "Load the sample dataset or clear restrictive filters.",
            }
        ]

    total_sales = kpis["total_sales"]

    # 1. Top Product Concentration
    prod_df = get_product_sales(std_df, top_n=5)
    if not prod_df.empty:
        top_p = prod_df.iloc[0]
        top3_share = float(prod_df.head(3)["Share (%)"].sum())
        insights.append(
            {
                "category": "Product Performance",
                "title": f"{top_p['Product']} leads revenue at ${top_p['Sales']:,.2f}",
                "detail": (
                    f"The best-selling product contributes {top_p['Share (%)']:.1f}% of total revenue "
                    f"({int(top_p['Quantity']):,} units across {int(top_p['Orders']):,} orders). "
                    f"Together, the top 3 products account for {top3_share:.1f}% of total sales."
                ),
                "action": "Prioritize inventory buffers and bundle promotions around top performers to protect revenue.",
            }
        )

    # 2. Category Performance
    cat_df = get_category_sales(std_df)
    if len(cat_df) >= 2:
        best_cat = cat_df.iloc[0]
        weak_cat = cat_df.iloc[-1]
        insights.append(
            {
                "category": "Category Mix",
                "title": f"{best_cat['Category']} dominates with {best_cat['Share (%)']:.1f}% share",
                "detail": (
                    f"{best_cat['Category']} generated ${best_cat['Sales']:,.2f}, whereas "
                    f"{weak_cat['Category']} generated ${weak_cat['Sales']:,.2f} ({weak_cat['Share (%)']:.1f}% share) — "
                    f"a {best_cat['Sales'] / max(weak_cat['Sales'], 1):.1f}x gap."
                ),
                "action": f"Test targeted cross-selling campaigns to lift {weak_cat['Category']} order attachment rates.",
            }
        )

    # 3. Regional Opportunity
    reg_df = get_region_sales(std_df)
    if len(reg_df) >= 2:
        best_reg = reg_df.iloc[0]
        low_reg = reg_df.iloc[-1]
        gap_pct = (best_reg["Sales"] - low_reg["Sales"]) / max(low_reg["Sales"], 1) * 100.0
        insights.append(
            {
                "category": "Regional Strategy",
                "title": f"{best_reg['Region']} outperforms {low_reg['Region']} by {gap_pct:.1f}%",
                "detail": (
                    f"{best_reg['Region']} leads all regions with ${best_reg['Sales']:,.2f} "
                    f"({best_reg['Share (%)']:.1f}% share). {low_reg['Region']} trails at "
                    f"${low_reg['Sales']:,.2f} ({low_reg['Share (%)']:.1f}% share)."
                ),
                "action": f"Replicate top-performing marketing and fulfillment tactics from {best_reg['Region']} inside {low_reg['Region']}.",
            }
        )

    # 4. Seasonality & Monthly Peak
    monthly_df = get_monthly_sales(std_df)
    if len(monthly_df) >= 3:
        peak_m = monthly_df.loc[monthly_df["Sales"].idxmax()]
        low_m = monthly_df.loc[monthly_df["Sales"].idxmin()]
        insights.append(
            {
                "category": "Seasonality & Trends",
                "title": f"Peak monthly sales hit ${peak_m['Sales']:,.2f} in {peak_m['Year-Month']}",
                "detail": (
                    f"Monthly revenue ranged from a low of ${low_m['Sales']:,.2f} ({low_m['Year-Month']}) "
                    f"to a peak of ${peak_m['Sales']:,.2f} ({peak_m['Year-Month']}), "
                    f"averaging ${monthly_df['Sales'].mean():,.2f} per month."
                ),
                "action": f"Plan stock replenishment 6–8 weeks before peak months and schedule clearance offers during slow periods like {low_m['Year-Month'][5:]}.",
            }
        )

    # 5. Growth Trajectory
    if kpis["yoy_growth"] is not None:
        yearly_df = get_yearly_sales(std_df)
        if len(yearly_df) >= 2:
            direction = "grew" if kpis["yoy_growth"] >= 0 else "declined"
            insights.append(
                {
                    "category": "Annual Growth",
                    "title": f"Revenue {direction} {abs(kpis['yoy_growth']):.1f}% year-over-year",
                    "detail": (
                        f"Annual sales moved from ${yearly_df.iloc[-2]['Sales']:,.2f} in {yearly_df.iloc[-2]['Year Label']} "
                        f"to ${yearly_df.iloc[-1]['Sales']:,.2f} in {yearly_df.iloc[-1]['Year Label']}."
                    ),
                    "action": "Align staffing, warehouse capacity, and procurement budgets with the observed multi-year trajectory.",
                }
            )

    # 6. Profitability insight (if Profit exists)
    if kpis["profit_margin"] is not None and kpis["total_profit"] is not None:
        insights.append(
            {
                "category": "Profitability",
                "title": f"Overall profit margin stands at {kpis['profit_margin']:.1f}%",
                "detail": (
                    f"Total profit reached ${kpis['total_profit']:,.2f} on ${total_sales:,.2f} in revenue "
                    f"(average order value: ${kpis['avg_order_value']:,.2f})."
                ),
                "action": "Review heavily discounted SKUs to ensure promotional volume is not eroding net margin.",
            }
        )

    # 7. Machine Learning Forecast Insight
    if model_metrics is not None and forecast_df is not None and not forecast_df.empty:
        avg_fc = float(forecast_df["Predicted Sales"].mean())
        total_fc = float(forecast_df["Predicted Sales"].sum())
        insights.append(
            {
                "category": "ML Forecast Outlook",
                "title": f"Projected sales total ${total_fc:,.2f} across the next {len(forecast_df)} periods",
                "detail": (
                    f"The Random Forest model achieved R² = {model_metrics['r2']:.3f}, "
                    f"RMSE = ${model_metrics['rmse']:,.2f}, and MAE = ${model_metrics['mae']:,.2f} on unseen test data, "
                    f"forecasting an average of ${avg_fc:,.2f} per period."
                ),
                "action": "Use these forecasted bands to calibrate inventory purchasing targets and cash-flow planning.",
            }
        )

    return insights
