"""Evaluation helpers shared by all notebooks and the dashboard."""
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

SMOG_MONTHS = (10, 11, 12, 1)


def regression_metrics(y_true, y_pred) -> dict:
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": r2_score(y_true, y_pred),
    }


def seasonal_metrics(target_dates, y_true, y_pred) -> pd.DataFrame:
    """MAE and RMSE for smog months (Oct-Jan) versus the rest of the year."""
    tmp = pd.DataFrame({
        "month": pd.to_datetime(target_dates).dt.month.values,
        "y_true": np.asarray(y_true),
        "y_pred": np.asarray(y_pred),
    })
    tmp["period"] = np.where(tmp["month"].isin(SMOG_MONTHS), "Smog season (Oct-Jan)", "Other months")
    rows = []
    for name, g in tmp.groupby("period"):
        rows.append({
            "period": name,
            "days": len(g),
            "MAE": mean_absolute_error(g["y_true"], g["y_pred"]),
            "RMSE": float(np.sqrt(mean_squared_error(g["y_true"], g["y_pred"]))),
        })
    return pd.DataFrame(rows).set_index("period")
