"""
model.py
--------
Random Forest Regression pipeline for retail sales forecasting.

Performs time-series aggregation (Daily, Weekly, or Monthly), calendar and lag
feature engineering, chronological train/test splitting (avoiding data leakage),
model evaluation (R2, MAE, RMSE, MAPE), feature importance extraction, and
recursive multi-step future sales forecasting with tree-level uncertainty bands.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


@dataclass
class SalesModelResult:
    """Container holding trained model outputs and evaluation artifacts."""

    model: RandomForestRegressor
    frequency: str
    feature_columns: List[str]
    metrics: Dict[str, float]
    predictions_df: pd.DataFrame
    future_forecast_df: pd.DataFrame
    feature_importance_df: pd.DataFrame
    history_df: pd.DataFrame
    train_size: int
    test_size: int


FREQ_CONFIG = {
    "Weekly": {
        "rule": "W-MON",
        "offset": pd.DateOffset(weeks=1),
        "lags": [1, 2, 4],
        "rolling_windows": [4],
        "min_periods_required": 20,
        "default_horizon": 12,
        "max_horizon": 26,
        "unit_label": "weeks",
    },
    "Monthly": {
        "rule": "MS",
        "offset": pd.DateOffset(months=1),
        "lags": [1, 2],
        "rolling_windows": [3],
        "min_periods_required": 12,
        "default_horizon": 6,
        "max_horizon": 12,
        "unit_label": "months",
    },
    "Daily": {
        "rule": "D",
        "offset": pd.DateOffset(days=1),
        "lags": [1, 7, 14],
        "rolling_windows": [7, 14],
        "min_periods_required": 45,
        "default_horizon": 30,
        "max_horizon": 60,
        "unit_label": "days",
    },
}


def aggregate_sales_series(std_df: pd.DataFrame, frequency: str = "Weekly") -> pd.DataFrame:
    """Aggregate standardized transaction data into a continuous time series.

    Trims partial boundary buckets (e.g., an incomplete first/last week or month)
    so artificial end-of-period drops do not distort evaluation or forecasting.
    """
    if frequency not in FREQ_CONFIG:
        raise ValueError(f"Unsupported frequency '{frequency}'. Choose from {list(FREQ_CONFIG.keys())}.")

    valid = std_df.dropna(subset=["_date"]).copy()
    if valid.empty:
        raise ValueError("A valid date column is required for time-series forecasting.")

    min_date = valid["_date"].min()
    max_date = valid["_date"].max()

    rule = FREQ_CONFIG[frequency]["rule"]
    series = (
        valid.set_index("_date")["_sales"]
        .resample(rule)
        .sum()
        .reset_index()
        .rename(columns={"_date": "Date", "_sales": "Sales"})
    )
    series = series.sort_values("Date").reset_index(drop=True)

    # Drop incomplete boundary week/month buckets when plenty of periods exist
    if frequency == "Weekly" and len(series) > 6:
        if min_date.day_of_week > 1:
            series = series.iloc[1:].reset_index(drop=True)
        if len(series) > 6 and max_date.day_of_week < 5:
            series = series.iloc[:-1].reset_index(drop=True)
    elif frequency == "Monthly" and len(series) > 6:
        if min_date.day > 5:
            series = series.iloc[1:].reset_index(drop=True)
        days_in_last = pd.Timestamp(max_date.year, max_date.month, 1).days_in_month
        if len(series) > 6 and max_date.day < days_in_last - 4:
            series = series.iloc[:-1].reset_index(drop=True)

    return series


def _calendar_features(dt: pd.Timestamp, frequency: str) -> Dict[str, float]:
    """Generate cyclical and calendar features for a single timestamp.

    Note: Trend is handled separately via a linear baseline fit on training data
    only, so Random Forest focuses cleanly on seasonality and short-term dynamics
    and can generalize beyond the training date range.
    """
    month = dt.month
    feats: Dict[str, float] = {
        "month": float(month),
        "quarter": float((month - 1) // 3 + 1),
        "month_sin": float(np.sin(2.0 * np.pi * month / 12.0)),
        "month_cos": float(np.cos(2.0 * np.pi * month / 12.0)),
        "is_q4": 1.0 if month in (10, 11, 12) else 0.0,
        "is_holiday_peak": 1.0 if month in (11, 12) else 0.0,
    }
    if frequency == "Weekly":
        week = int(dt.isocalendar().week)
        feats["week_sin"] = float(np.sin(2.0 * np.pi * week / 52.0))
        feats["week_cos"] = float(np.cos(2.0 * np.pi * week / 52.0))
    elif frequency == "Daily":
        dow = dt.day_of_week
        feats["day_of_week"] = float(dow)
        feats["is_weekend"] = 1.0 if dow >= 5 else 0.0
        feats["dow_sin"] = float(np.sin(2.0 * np.pi * dow / 7.0))
        feats["dow_cos"] = float(np.cos(2.0 * np.pi * dow / 7.0))
    return feats


def _select_adaptive_lags(n_periods: int, frequency: str) -> Tuple[List[int], List[int]]:
    """Shrink lag/rolling windows gracefully when an uploaded dataset is short."""
    cfg = FREQ_CONFIG[frequency]
    max_allowed_lag = max(1, n_periods // 5)
    lags = [l for l in cfg["lags"] if l <= max_allowed_lag]
    if not lags:
        lags = [1]
    rolls = [w for w in cfg["rolling_windows"] if w <= max_allowed_lag]
    if not rolls and n_periods >= 8:
        rolls = [min(3, max_allowed_lag)]
    return lags, rolls


def _build_lagged_frame(
    series_df: pd.DataFrame,
    frequency: str,
    lags: List[int],
    rolling_windows: List[int],
    trend_values: np.ndarray,
) -> Tuple[pd.DataFrame, List[str]]:
    """Build supervised feature matrix using calendar + detrended lag features.

    Detrending both the target and lag features prevents Random Forest from
    failing to generalize when future revenue sits above the historical range.
    """
    rows = []
    sales_values = series_df["Sales"].to_numpy(dtype=float)
    resid_values = sales_values - trend_values

    for i, row in series_df.iterrows():
        feat = _calendar_features(pd.Timestamp(row["Date"]), frequency)
        for lag in lags:
            feat[f"lag_{lag}"] = resid_values[i - lag] if i - lag >= 0 else np.nan
        for win in rolling_windows:
            if i - win >= 0:
                feat[f"roll_mean_{win}"] = float(np.mean(resid_values[i - win : i]))
            else:
                feat[f"roll_mean_{win}"] = np.nan
        feat["time_idx"] = float(i)
        feat["trend"] = float(trend_values[i])
        feat["Date"] = row["Date"]
        feat["Sales"] = float(sales_values[i])
        feat["Target_Resid"] = float(resid_values[i])
        rows.append(feat)

    feat_df = pd.DataFrame(rows)
    feature_cols = [c for c in feat_df.columns if c not in ("Date", "Sales", "Target_Resid", "time_idx", "trend")]
    feat_df = feat_df.dropna(subset=feature_cols).reset_index(drop=True)
    return feat_df, feature_cols


def _fit_deseasonalized_trend(dates: pd.Series, time_idx: np.ndarray, values: np.ndarray) -> Tuple[float, float]:
    """Fit a linear trend (slope, intercept) strictly on training data.

    When >= 12 months of history are available, includes annual sine/cosine
    terms in the OLS fit so seasonal peaks near either end of the training
    window do not bias the long-term slope estimate.
    """
    if len(time_idx) < 4 or np.std(time_idx) == 0:
        return 0.0, float(np.mean(values)) if len(values) > 0 else 0.0

    dt_series = pd.to_datetime(dates)
    span_days = int((dt_series.max() - dt_series.min()).days)
    if span_days >= 330 and len(time_idx) >= 12:
        month_frac = (dt_series.dt.day_of_year.to_numpy(dtype=float)) / 365.25
        X = np.column_stack(
            [
                np.ones(len(time_idx)),
                time_idx,
                np.sin(2.0 * np.pi * month_frac),
                np.cos(2.0 * np.pi * month_frac),
            ]
        )
        beta, *_ = np.linalg.lstsq(X, values, rcond=None)
        return float(beta[1]), float(beta[0])

    slope, intercept = np.polyfit(time_idx, values, 1)
    return float(slope), float(intercept)


def _safe_mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Mean Absolute Percentage Error while avoiding division by zero."""
    mask = np.abs(y_true) > 1e-6
    if not np.any(mask):
        return 0.0
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100.0)


def _predict_with_interval(
    model: RandomForestRegressor,
    X_row: pd.DataFrame,
    trend_value: float = 0.0,
) -> Tuple[float, float, float]:
    """Predict point estimate and 10th–90th percentile interval across forest trees."""
    tree_preds = np.array(
        [tree.predict(X_row.to_numpy())[0] + trend_value for tree in model.estimators_],
        dtype=float,
    )
    mean_pred = float(np.mean(tree_preds))
    lower = float(max(0.0, np.percentile(tree_preds, 10)))
    upper = float(max(lower, np.percentile(tree_preds, 90)))
    return max(0.0, mean_pred), lower, upper


def train_and_forecast(
    std_df: pd.DataFrame,
    frequency: str = "Weekly",
    test_ratio: float = 0.2,
    n_estimators: int = 200,
    max_depth: int = 10,
    forecast_periods: int = 12,
    random_state: int = 42,
) -> SalesModelResult:
    """Train a detrended Random Forest Regressor and forecast future retail sales.

    A linear trend baseline is fit strictly on training observations so the Random
    Forest models seasonal/cyclical & lag patterns without failing to extrapolate
    multi-year revenue growth.
    """
    series_df = aggregate_sales_series(std_df, frequency=frequency)
    n_periods = len(series_df)
    min_req = FREQ_CONFIG[frequency]["min_periods_required"]

    if n_periods < min_req:
        raise ValueError(
            f"Not enough historical {FREQ_CONFIG[frequency]['unit_label']} ({n_periods} found; "
            f"at least {min_req} required) for {frequency} forecasting. "
            "Try switching aggregation frequency or uploading a dataset spanning a longer period."
        )

    lags, rolling_windows = _select_adaptive_lags(n_periods, frequency)
    all_t = np.arange(n_periods, dtype=float)

    # Determine chronological split point on the base series BEFORE fitting trend (zero leakage)
    max_lag = max(lags + rolling_windows) if (lags or rolling_windows) else 0
    usable_n = n_periods - max_lag
    if usable_n < 8:
        raise ValueError(
            "Insufficient usable rows after creating lag features. "
            "Try a finer aggregation frequency (e.g., Weekly or Daily)."
        )

    test_count = int(round(usable_n * test_ratio))
    test_count = max(2, min(usable_n - 5, test_count))
    raw_split_idx = n_periods - test_count

    # Fit deseasonalized linear trend strictly on pre-test observations (no leakage)
    pre_test_series = series_df.iloc[:raw_split_idx]
    slope, intercept = _fit_deseasonalized_trend(
        pre_test_series["Date"],
        pre_test_series.index.to_numpy(dtype=float),
        pre_test_series["Sales"].to_numpy(dtype=float),
    )
    trend_eval = slope * all_t + intercept

    feat_df, feature_cols = _build_lagged_frame(series_df, frequency, lags, rolling_windows, trend_eval)
    if len(feat_df) < 8:
        raise ValueError(
            "Insufficient usable rows after creating lag features. "
            "Try a finer aggregation frequency (e.g., Weekly or Daily)."
        )

    split_idx = max(5, min(len(feat_df) - 2, len(feat_df) - test_count))
    train_df = feat_df.iloc[:split_idx].copy()
    test_df = feat_df.iloc[split_idx:].copy()

    y_train = train_df["Sales"].to_numpy(dtype=float)
    y_test = test_df["Sales"].to_numpy(dtype=float)
    trend_train = train_df["trend"].to_numpy(dtype=float)
    trend_test = test_df["trend"].to_numpy(dtype=float)
    y_train_resid = train_df["Target_Resid"].to_numpy(dtype=float)

    X_train = train_df[feature_cols]
    X_test = test_df[feature_cols]

    # Regularized Random Forest prevents memorizing noise in short retail series
    min_leaf = 4 if frequency == "Daily" else (3 if frequency == "Weekly" else 2)
    model = RandomForestRegressor(
        n_estimators=int(n_estimators),
        max_depth=int(max_depth) if max_depth > 0 else None,
        min_samples_split=4,
        min_samples_leaf=min_leaf,
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(X_train, y_train_resid)

    y_train_pred = np.maximum(0.0, model.predict(X_train) + trend_train)
    y_test_pred = np.maximum(0.0, model.predict(X_test) + trend_test)

    mae = float(mean_absolute_error(y_test, y_test_pred))
    rmse = float(np.sqrt(mean_squared_error(y_test, y_test_pred)))
    r2 = float(r2_score(y_test, y_test_pred)) if len(y_test) >= 2 else 0.0
    mape = _safe_mape(y_test, y_test_pred)
    train_r2 = float(r2_score(y_train, y_train_pred)) if len(y_train) >= 2 else 0.0

    # Combine train and test predictions for visualization
    pred_train = pd.DataFrame(
        {
            "Date": train_df["Date"].values,
            "Actual Sales": y_train,
            "Predicted Sales": np.round(y_train_pred, 2),
            "Residual": np.round(y_train - y_train_pred, 2),
            "Split": "Train",
        }
    )
    pred_test = pd.DataFrame(
        {
            "Date": test_df["Date"].values,
            "Actual Sales": y_test,
            "Predicted Sales": np.round(y_test_pred, 2),
            "Residual": np.round(y_test - y_test_pred, 2),
            "Split": "Test",
        }
    )
    predictions_df = pd.concat([pred_train, pred_test], ignore_index=True)

    # Feature importance table
    importance_df = (
        pd.DataFrame(
            {
                "Feature": feature_cols,
                "Importance": model.feature_importances_,
            }
        )
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )
    importance_df["Importance (%)"] = (importance_df["Importance"] * 100.0).round(2)

    # Refit deseasonalized trend + forest on full historical series before forecasting
    f_slope, f_intercept = _fit_deseasonalized_trend(
        series_df["Date"],
        all_t,
        series_df["Sales"].to_numpy(dtype=float),
    )
    trend_full_all = f_slope * all_t + f_intercept
    full_feat_df, _ = _build_lagged_frame(series_df, frequency, lags, rolling_windows, trend_full_all)

    forecast_model = RandomForestRegressor(
        n_estimators=int(n_estimators),
        max_depth=int(max_depth) if max_depth > 0 else None,
        min_samples_split=4,
        min_samples_leaf=min_leaf,
        random_state=random_state,
        n_jobs=-1,
    )
    forecast_model.fit(full_feat_df[feature_cols], full_feat_df["Target_Resid"].to_numpy(dtype=float))

    # Recursive multi-step forecast using detrended residual lags
    history_resids = list(series_df["Sales"].to_numpy(dtype=float) - trend_full_all)
    last_date = pd.Timestamp(series_df["Date"].iloc[-1])
    next_idx = len(series_df)
    offset = FREQ_CONFIG[frequency]["offset"]

    future_rows = []
    for step in range(1, int(forecast_periods) + 1):
        future_date = last_date + offset * step
        t_future = float(next_idx + step - 1)
        trend_future = f_slope * t_future + f_intercept

        feat = _calendar_features(future_date, frequency)
        for lag in lags:
            feat[f"lag_{lag}"] = history_resids[-lag] if len(history_resids) >= lag else 0.0
        for win in rolling_windows:
            window_vals = history_resids[-win:] if len(history_resids) >= win else history_resids
            feat[f"roll_mean_{win}"] = float(np.mean(window_vals))

        X_future = pd.DataFrame([feat])[feature_cols]
        pred_val, lower, upper = _predict_with_interval(forecast_model, X_future, trend_value=trend_future)

        history_resids.append(pred_val - trend_future)
        future_rows.append(
            {
                "Date": future_date,
                "Predicted Sales": round(pred_val, 2),
                "Lower Bound": round(lower, 2),
                "Upper Bound": round(upper, 2),
            }
        )

    future_forecast_df = pd.DataFrame(future_rows)

    metrics = {
        "r2": r2,
        "train_r2": train_r2,
        "mae": mae,
        "rmse": rmse,
        "mape": mape,
    }

    return SalesModelResult(
        model=model,
        frequency=frequency,
        feature_columns=feature_cols,
        metrics=metrics,
        predictions_df=predictions_df,
        future_forecast_df=future_forecast_df,
        feature_importance_df=importance_df,
        history_df=series_df,
        train_size=int(len(train_df)),
        test_size=int(len(test_df)),
    )
