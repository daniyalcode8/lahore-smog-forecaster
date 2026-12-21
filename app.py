"""
Lahore Smog Forecaster - Streamlit dashboard
Run from the project folder with:   streamlit run app.py
"""
import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.categories import (ADVICE, CATEGORY_ORDER, COLORS, UPPER_LIMITS,  # noqa: E402
                            pm25_to_category)
from src.features import SMOG_MONTHS, build_features, get_feature_columns  # noqa: E402
from src.model_loader import get_model_path  # noqa: E402

st.set_page_config(page_title="Lahore Smog Forecaster", page_icon="🌫️", layout="wide")

FEATURES = get_feature_columns()
MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

# --------------------------------------------------------------------------------------
# Loading data, models and reports (cached so the app stays fast)
# --------------------------------------------------------------------------------------
@st.cache_data
def load_clean():
    return pd.read_csv(ROOT / "data" / "processed" / "lahore_clean.csv", parse_dates=["date"])


@st.cache_data
def load_feature_rows():
    return build_features(load_clean(), with_target=False).set_index("date")


@st.cache_resource
def load_models():
    best = joblib.load(get_model_path("best_model.pkl"))
    final = joblib.load(get_model_path("final_model.pkl"))
    return best, final


@st.cache_resource
def load_horizon():
    """Load optional 3-day forecasting models."""
    info_path = ROOT / "models" / "horizon_info.json"
    if not info_path.exists():
        return None
    with open(info_path, encoding="utf-8") as f:
        h_info = json.load(f)
    train = joblib.load(get_model_path("horizon_models_train.pkl"))
    final = joblib.load(get_model_path("horizon_models_final.pkl"))
    return train, final, h_info


@st.cache_data
def load_info():
    with open(ROOT / "models" / "model_info.json") as f:
        return json.load(f)


@st.cache_data
def load_report(name, **kwargs):
    return pd.read_csv(ROOT / "reports" / name, **kwargs)


def check_files():
    needed = [
        "data/processed/lahore_clean.csv",
        "models/model_info.json", "reports/model_comparison.csv", "reports/test_predictions.csv",
        "reports/seasonal_results.csv", "reports/category_accuracy.csv",
        "reports/group_importance.csv", "reports/feature_importance.csv",
    ]
    return [p for p in needed if not (ROOT / p).exists()]


# --------------------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------------------
def category_card(value, title):
    cat = pm25_to_category(value)
    st.markdown(
        f"""
        <div style="background:{COLORS[cat]};padding:18px 22px;border-radius:14px;color:white;">
          <div style="font-size:0.95rem;opacity:0.9;">{title}</div>
          <div style="font-size:2.6rem;font-weight:700;line-height:1.1;">{value:.0f} <span style="font-size:1.1rem;font-weight:400;">µg/m³</span></div>
          <div style="font-size:1.3rem;font-weight:600;margin-top:4px;">{cat}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    return cat


def add_category_bands(ax, ymax):
    edges = [0] + UPPER_LIMITS + [max(ymax, UPPER_LIMITS[-1] + 50)]
    for lo, hi, name in zip(edges[:-1], edges[1:], CATEGORY_ORDER):
        ax.axhspan(lo, hi, color=COLORS[name], alpha=0.10, lw=0)


def footer():
    st.divider()
    st.caption(
        "Data: daily PM2.5 and pollutants for Lahore from the Open-Meteo Air Quality service "
        "(CAMS global model) and weather from the Open-Meteo Historical Weather API. These are "
        "model-based values, not readings from a single sensor. This tool is an academic project "
        "and is not official health advice."
    )


# --------------------------------------------------------------------------------------
# Page 1: Forecast
# --------------------------------------------------------------------------------------
def page_forecast():
    clean, rows, info = load_clean(), load_feature_rows(), load_info()
    best, final = load_models()
    actual = clean.set_index("date")["pm2_5"]

    st.title("🌫️ Lahore Smog Forecaster")
    st.write("Predicts **tomorrow's PM2.5** (the fine particles that make up smog) from today's "
             "air quality, recent trend, weather and season.")

    latest = rows.index.max()
    sel_date = st.date_input(
        "Choose the day you are forecasting FROM (the forecast is for the next day)",
        value=latest.date(), min_value=rows.index.min().date(), max_value=latest.date(),
    )
    sel = pd.Timestamp(sel_date)
    target_date = sel + pd.Timedelta(days=1)
    x = rows.loc[[sel], FEATURES]

    test_start = pd.Timestamp(info["test_period"][0])
    if sel == latest:
        model, mode = final, "latest"
    else:
        model = best
        mode = "backtest" if target_date >= test_start else "train"

    pred = max(float(model.predict(x)[0]), 0.0)
    err = info["typical_error_80pct"]
    today_val = float(actual.loc[sel])
    true_val = actual.get(target_date, np.nan)

    if mode == "latest":
        st.info(f"This is the **latest day in the dataset** ({sel.date()}), so the forecast for "
                f"{target_date.date()} is a genuine prediction that has no known answer yet. "
                "For a live forecast of tomorrow, this app would be connected to a live data feed.")
    elif mode == "backtest":
        st.success("**Honest backtest.** This day is in the test period, which the model never saw "
                   "during training, so the comparison below is a fair measure of accuracy.")
    else:
        st.warning("**Training-period day.** The model learned from this period, so the match below "
                   "looks better than real-world performance. Use the *Model performance* page for "
                   "honest accuracy.")

    c1, c2, c3 = st.columns([1, 1.3, 1])
    with c1:
        category_card(today_val, f"Measured on {sel.date():%d %b %Y}")
    with c2:
        cat = category_card(pred, f"Forecast for {target_date:%d %b %Y}")
    with c3:
        st.metric("Likely range", f"{max(pred - err, 0):.0f} to {pred + err:.0f} µg/m³")
        st.caption(f"On past unseen days, 80% of forecasts were within ±{err:.0f} µg/m³.")
        if not np.isnan(true_val):
            st.metric("What actually happened", f"{true_val:.0f} µg/m³ ({pm25_to_category(true_val)})",
                      delta=f"{pred - true_val:+.0f} forecast error", delta_color="off")

    st.markdown(f"**What to do ({cat}):** {ADVICE[cat]}")

    # 3-day outlook (extension)
    horizon = load_horizon()
    if horizon is not None:
        h_train, h_final, h_info = horizon
        models_h = h_final if mode == "latest" else h_train
        st.subheader("📅 3-day outlook")
        cols = st.columns(3)
        for col, h in zip(cols, [1, 2, 3]):
            p_h = max(float(models_h[h].predict(x)[0]), 0.0)
            e_h = h_info[str(h)]["typical_error_80pct"]
            d_h = sel + pd.Timedelta(days=h)
            with col:
                category_card(p_h, f"{d_h:%a %d %b} (+{h} day{'s' if h > 1 else ''})")
                st.caption(f"Likely range {max(p_h - e_h, 0):.0f} to {p_h + e_h:.0f} µg/m³")
                if d_h in actual.index:
                    st.caption(f"Actual: {actual.loc[d_h]:.0f} µg/m³ ({pm25_to_category(actual.loc[d_h])})")
        st.caption("Forecasts further ahead are less certain, which is why the likely range widens each day.")

    # Chart: last 30 days + forecast point
    hist = actual.loc[sel - pd.Timedelta(days=29): sel]
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ymax = max(hist.max(), pred + err, 0 if np.isnan(true_val) else true_val) * 1.1
    add_category_bands(ax, ymax)
    ax.plot(hist.index, hist.values, color="black", linewidth=1.8, label="Measured PM2.5")
    ax.errorbar([target_date], [pred], yerr=[[min(err, pred)], [err]], fmt="o", color=COLORS[cat],
                markersize=10, capsize=5, label="Forecast (with typical error)")
    if not np.isnan(true_val):
        ax.scatter([target_date], [true_val], marker="*", s=220, color="black", zorder=5,
                   label="Actual next day")
    ax.set_ylim(0, ymax)
    ax.set_ylabel("PM2.5 (µg/m³)")
    ax.set_title("Last 30 days and the next-day forecast (shaded bands = health categories)")
    ax.legend(loc="upper left")
    fig.autofmt_xdate()
    st.pyplot(fig)
    plt.close(fig)

    with st.expander("What the model saw on this day"):
        r = rows.loc[sel]
        show = pd.DataFrame({
            "Feature": ["PM2.5 today", "PM2.5 yesterday", "7-day average PM2.5", "Change since yesterday",
                        "Wind speed (km/h)", "Humidity (%)", "Mean temperature (°C)"],
            "Value": [r["pm2_5"], r["pm2_5_lag1"], r["pm2_5_roll7"], r["pm2_5_diff1"],
                      r["wind_speed"], r["humidity"], r["temp_mean"]],
        })
        show["Value"] = show["Value"].round(1)
        st.dataframe(show, hide_index=True)
    footer()


# --------------------------------------------------------------------------------------
# Page 2: History
# --------------------------------------------------------------------------------------
def page_history():
    clean = load_clean().copy()
    st.title("📈 Smog history in Lahore")

    d0, d1 = clean["date"].min().date(), clean["date"].max().date()
    start, end = st.slider("Time period", min_value=d0, max_value=d1, value=(d0, d1))
    sub = clean[(clean["date"] >= pd.Timestamp(start)) & (clean["date"] <= pd.Timestamp(end))]

    fig, ax = plt.subplots(figsize=(11, 4.2))
    add_category_bands(ax, sub["pm2_5"].max() * 1.1)
    ax.plot(sub["date"], sub["pm2_5"], color="lightgray", label="Daily PM2.5")
    ax.plot(sub["date"], sub["pm2_5"].rolling(30, min_periods=5).mean(), color="crimson", linewidth=2,
            label="30-day average")
    ax.set_ylim(0, sub["pm2_5"].max() * 1.1)
    ax.set_ylabel("PM2.5 (µg/m³)")
    ax.legend(loc="upper left")
    ax.set_title("Daily PM2.5 (shaded bands = health categories)")
    st.pyplot(fig)
    plt.close(fig)

    a, b = st.columns(2)
    with a:
        month = clean.assign(month=clean["date"].dt.month).groupby("month")["pm2_5"].mean()
        fig, ax = plt.subplots(figsize=(6, 3.8))
        ax.bar([MONTH_NAMES[m - 1] for m in month.index], month.values,
               color=["crimson" if m in SMOG_MONTHS else "steelblue" for m in month.index])
        ax.set_title("Average PM2.5 by month (red = smog season)")
        ax.set_ylabel("µg/m³")
        st.pyplot(fig)
        plt.close(fig)
    with b:
        cats = pd.Series(pm25_to_category(sub["pm2_5"].values)).value_counts().reindex(CATEGORY_ORDER).fillna(0)
        fig, ax = plt.subplots(figsize=(6, 3.8))
        ax.bar(cats.index, cats.values, color=[COLORS[c] for c in cats.index])
        ax.set_title("Days per health category (selected period)")
        ax.set_ylabel("Days")
        st.pyplot(fig)
        plt.close(fig)

    st.subheader("Smog seasons compared (October to January)")
    sm = clean[clean["date"].dt.month.isin(SMOG_MONTHS)].copy()
    sm["season"] = np.where(sm["date"].dt.month >= 10, sm["date"].dt.year, sm["date"].dt.year - 1)
    sm["season"] = sm["season"].astype(str) + "-" + (sm["season"] + 1).astype(str).str[-2:]
    sm["bad"] = sm["pm2_5"] > UPPER_LIMITS[1]
    table = sm.groupby("season").agg(Days=("pm2_5", "size"), Average=("pm2_5", "mean"),
                                     Peak=("pm2_5", "max"), Unhealthy_or_worse=("bad", "mean"))
    table["Unhealthy_or_worse"] = (table["Unhealthy_or_worse"] * 100).round(0)
    table = table.rename(columns={"Average": "Average PM2.5", "Peak": "Peak PM2.5",
                                  "Unhealthy_or_worse": "% days Unhealthy or worse"}).round(1)
    st.dataframe(table)
    st.caption("A season with fewer than about 120 days is incomplete in the dataset.")
    footer()


# --------------------------------------------------------------------------------------
# Page 3: Model performance
# --------------------------------------------------------------------------------------
def page_performance():
    info = load_info()
    st.title("🧪 How good is the model?")
    st.write(
        f"All scores below come from the **test period** ({info['test_period'][0]} to "
        f"{info['test_period'][1]}), which no model saw during training. The model type "
        f"(**{info['model_name']}**) was chosen using cross-validation on the training period only."
    )

    comp = load_report("model_comparison.csv", index_col=0)
    st.subheader("Models versus simple baselines")
    st.dataframe(comp.round(3).style.highlight_min(subset=["MAE", "RMSE"], color="#c8e6c9")
                 .highlight_max(subset=["R2"], color="#c8e6c9"))
    st.caption("MAE = average error in µg/m³. RMSE = like MAE but punishes big misses. "
               "R² = share of the day-to-day ups and downs explained (1 is perfect). "
               "Green = best in each column. Baselines use no machine learning.")

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    colors = ["lightgray" if str(i).startswith("Baseline") else "steelblue" for i in comp.index]
    for ax, metric in zip(axes, ["MAE", "RMSE"]):
        ax.barh(comp.index, comp[metric], color=colors)
        ax.invert_yaxis()
        ax.set_title(f"{metric} (lower is better)")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Smog season versus other months")
    seas = load_report("seasonal_results.csv")
    st.dataframe(seas.pivot(index="Model", columns="period", values="MAE").round(2))
    st.caption("MAE in µg/m³. Errors are larger in the smog season because pollution is higher and "
               "changes more sharply.")

    st.subheader("Health category accuracy")
    st.dataframe((load_report("category_accuracy.csv", index_col=0) * 100).round(1))

    pred = load_report("test_predictions.csv", parse_dates=["date", "target_date"])
    left, right = st.columns([1.4, 1])
    with left:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(pred["target_date"], pred["actual"], color="black", linewidth=1.6, label="Actual")
        ax.plot(pred["target_date"], pred["forecast"], color="crimson", linewidth=1.3, label="Forecast")
        ax.set_title("Test period: actual vs forecast")
        ax.set_ylabel("PM2.5 (µg/m³)")
        ax.legend()
        fig.autofmt_xdate()
        st.pyplot(fig)
        plt.close(fig)
    with right:
        labels = [c for c in CATEGORY_ORDER if c in set(pred["actual_category"]) | set(pred["forecast_category"])]
        cm = pd.crosstab(pred["actual_category"], pred["forecast_category"]).reindex(
            index=labels, columns=labels, fill_value=0)
        fig, ax = plt.subplots(figsize=(4.8, 4))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title("Category confusion matrix")
        ax.set_yticklabels(ax.get_yticklabels(), rotation=0)
        st.pyplot(fig)
        plt.close(fig)

    hz_path = ROOT / "reports" / "horizon_results.csv"
    if hz_path.exists():
        st.subheader("Forecasting further ahead (1 to 3 days)")
        hz = pd.read_csv(hz_path, index_col=0)
        st.dataframe(hz[["Model MAE", "Baseline MAE", "MAE improvement %", "Model R2",
                         "Category accuracy %"]].round(2))
        st.caption("Error grows with forecast distance. The baseline assumes the value stays the same "
                   "as today.")

    haz = pred[pred["actual_category"] == "Hazardous"]
    if len(haz):
        caught = (haz["forecast_category"] == "Hazardous").mean() * 100
        st.warning(f"**Limitation:** only {caught:.0f}% of truly Hazardous days were forecast as "
                   "Hazardous. Very severe days are the hardest to anticipate.")
    st.info("**Other limitations:** the forecast covers the next day only; the data is model-based, not "
            "from a single ground sensor; and the dataset ends in February 2026.")
    footer()


# --------------------------------------------------------------------------------------
# Page 4: Drivers and what-if
# --------------------------------------------------------------------------------------
def page_drivers():
    clean, rows, info = load_clean(), load_feature_rows(), load_info()
    _, final = load_models()
    st.title("🔍 What drives smog, and what-if")

    st.subheader("What the model relies on")
    gi = load_report("group_importance.csv", index_col=0).iloc[:, 0].sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(9, 3.2))
    ax.barh(gi.index, gi.values, color="steelblue")
    ax.invert_yaxis()
    ax.set_xlabel("Increase in forecast error (RMSE, µg/m³) when this group is scrambled")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.caption("A bigger bar means the model depends more on that group of information.")
    top = load_report("feature_importance.csv").head(10)
    top["importance"] = top["importance"].round(3)
    with st.expander("Top 10 individual features"):
        st.dataframe(top[["feature", "importance"]], hide_index=True)

    st.divider()
    st.subheader("What-if: enter your own conditions")
    st.write("Set today's conditions and see the model's forecast for tomorrow. "
             "This is a simplified tool: details you do not set are kept at their latest recorded "
             "values, earlier days are assumed equal to yesterday, and PM10, CO, NO2, SO2 and aerosol "
             "depth are scaled in proportion to PM2.5.")

    base = rows.iloc[-1][FEATURES].copy()
    hi = float(np.ceil(clean["pm2_5"].max()))
    c1, c2 = st.columns(2)
    with c1:
        today = st.slider("PM2.5 today (µg/m³)", 0.0, hi, float(round(base["pm2_5"])), 1.0)
        yest = st.slider("PM2.5 yesterday (µg/m³)", 0.0, hi, float(round(base["pm2_5_lag1"])), 1.0)
        avg7 = st.slider("Average PM2.5 over the last 7 days (µg/m³)", 0.0, hi,
                         float(round(base["pm2_5_roll7"])), 1.0)
    with c2:
        wind = st.slider("Wind speed (km/h)", float(clean["wind_speed"].min().round()),
                         float(clean["wind_speed"].max().round()), float(round(base["wind_speed"])), 0.5)
        hum = st.slider("Humidity (%)", 0.0, 100.0, float(round(base["humidity"])), 1.0)
        temp = st.slider("Mean temperature (°C)", float(clean["temp_mean"].min().round()),
                         float(clean["temp_mean"].max().round()), float(round(base["temp_mean"])), 0.5)
    when = st.date_input("Date of today's conditions (sets the season)", value=rows.index.max().date())
    when = pd.Timestamp(when)

    row = base.copy()
    ratio = float(np.clip(today / max(base["pm2_5"], 1.0), 0.1, 8.0))
    for col in ["pm10", "carbon_monoxide", "nitrogen_dioxide", "sulphur_dioxide", "aerosol_optical_depth"]:
        row[col] = base[col] * ratio
    row["pm2_5"] = today
    row["pm2_5_lag1"] = row["pm2_5_lag2"] = row["pm2_5_lag3"] = yest
    row["pm2_5_lag7"] = row["pm2_5_roll7"] = row["pm2_5_roll14"] = avg7
    row["pm2_5_roll3"] = (today + 2 * yest) / 3
    row["pm2_5_diff1"] = today - yest
    row["wind_speed"] = row["wind_speed_roll3"] = wind
    row["humidity"] = row["humidity_roll3"] = hum
    shift = temp - base["temp_mean"]
    row["temp_mean"], row["temp_max"], row["temp_min"] = temp, base["temp_max"] + shift, base["temp_min"] + shift
    doy = when.dayofyear
    row["month"], row["day_of_week"], row["day_of_year"] = when.month, when.dayofweek, doy
    row["doy_sin"], row["doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    row["is_smog_season"] = int(when.month in SMOG_MONTHS)

    pred = max(float(final.predict(pd.DataFrame([row[FEATURES]]))[0]), 0.0)
    err = info["typical_error_80pct"]
    a, b = st.columns([1, 2])
    with a:
        cat = category_card(pred, "Forecast for tomorrow")
    with b:
        st.metric("Likely range", f"{max(pred - err, 0):.0f} to {pred + err:.0f} µg/m³")
        st.markdown(f"**What to do ({cat}):** {ADVICE[cat]}")
    footer()


# --------------------------------------------------------------------------------------
# Navigation
# --------------------------------------------------------------------------------------
missing = check_files()
if missing:
    st.error("Some project files are missing, so the dashboard cannot start:")
    st.code("\n".join(missing))
    st.write("Run notebooks 01, 02 and 03 first (in order), then start the app again.")
    st.stop()

info = load_info()
st.sidebar.title("🌫️ Lahore Smog Forecaster")
page = st.sidebar.radio("Go to", ["Forecast", "History", "Model performance", "Drivers & what-if"], key="page")
st.sidebar.divider()
st.sidebar.caption(f"Model: **{info['model_name']}**")
st.sidebar.caption(f"Test MAE: {info['test_metrics']['MAE']:.1f} µg/m³ · R²: {info['test_metrics']['R2']:.2f}")
st.sidebar.caption(f"Data until: {info['final_model_trained_until']}")

{"Forecast": page_forecast, "History": page_history,
 "Model performance": page_performance, "Drivers & what-if": page_drivers}[page]()