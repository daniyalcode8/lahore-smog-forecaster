"""
Feature engineering for the Lahore Smog Forecaster.

Task: given everything known up to the END of day t, predict PM2.5 on day t+1.

Every feature at row t uses ONLY data from day t or earlier (no future data),
so there is no data leakage. The dashboard reuses this same function.
"""
import numpy as np
import pandas as pd

TARGET = "pm2_5_next_day"

# Raw measurements of "today" that we use directly as features
CURRENT_POLLUTANTS = [
    "pm2_5", "pm10", "carbon_monoxide", "nitrogen_dioxide", "sulphur_dioxide",
    "ozone", "aerosol_optical_depth", "dust", "uv_index",
]
CURRENT_WEATHER = [
    "temp_mean", "temp_max", "temp_min", "humidity", "wind_speed",
    "pressure", "precipitation",
]

# Smog season months (October to January)
SMOG_MONTHS = (10, 11, 12, 1)


def build_features(df: pd.DataFrame, with_target: bool = True) -> pd.DataFrame:
    """
    df: daily data with columns 'date', the pollutant columns and the weather columns.
    with_target=True  -> used for training; adds the target and drops rows without it.
    with_target=False -> used by the dashboard; keeps the latest day so tomorrow can be predicted.
    """
    d = df.copy().sort_values("date").reset_index(drop=True)
    d["date"] = pd.to_datetime(d["date"])

    # ---- Lag features: PM2.5 of 1, 2, 3 and 7 days ago ----
    for k in (1, 2, 3, 7):
        d[f"pm2_5_lag{k}"] = d["pm2_5"].shift(k)

    # ---- Rolling averages (window includes today and earlier days only) ----
    for w in (3, 7, 14):
        d[f"pm2_5_roll{w}"] = d["pm2_5"].rolling(w).mean()
    d["pm2_5_std7"] = d["pm2_5"].rolling(7).std()

    # ---- Change since yesterday (is smog getting worse or better?) ----
    d["pm2_5_diff1"] = d["pm2_5"] - d["pm2_5_lag1"]

    # ---- Recent weather trend ----
    d["wind_speed_roll3"] = d["wind_speed"].rolling(3).mean()
    d["humidity_roll3"] = d["humidity"].rolling(3).mean()

    # ---- Calendar and season features (describe TODAY's date) ----
    d["month"] = d["date"].dt.month
    d["day_of_week"] = d["date"].dt.dayofweek
    d["day_of_year"] = d["date"].dt.dayofyear
    d["doy_sin"] = np.sin(2 * np.pi * d["day_of_year"] / 365.25)
    d["doy_cos"] = np.cos(2 * np.pi * d["day_of_year"] / 365.25)
    d["is_smog_season"] = d["month"].isin(SMOG_MONTHS).astype(int)

    feature_cols = get_feature_columns()

    if with_target:
        d[TARGET] = d["pm2_5"].shift(-1)          # tomorrow's PM2.5
        d["target_date"] = d["date"] + pd.Timedelta(days=1)
        d = d.dropna(subset=feature_cols + [TARGET])
        keep = ["date", "target_date"] + feature_cols + [TARGET]
    else:
        d = d.dropna(subset=feature_cols)
        keep = ["date"] + feature_cols

    return d[keep].reset_index(drop=True)


def get_feature_columns() -> list:
    engineered = [
        "pm2_5_lag1", "pm2_5_lag2", "pm2_5_lag3", "pm2_5_lag7",
        "pm2_5_roll3", "pm2_5_roll7", "pm2_5_roll14", "pm2_5_std7",
        "pm2_5_diff1", "wind_speed_roll3", "humidity_roll3",
        "month", "day_of_week", "day_of_year", "doy_sin", "doy_cos", "is_smog_season",
    ]
    return CURRENT_POLLUTANTS + CURRENT_WEATHER + engineered
