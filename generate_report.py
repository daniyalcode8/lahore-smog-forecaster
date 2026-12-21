"""
Generate the project report (Word .docx) from the saved results.

Run from the project folder (with the venv active):   python generate_report.py
Output: Lahore_Smog_Forecaster_Report.docx

Every number in the report is read from your own result files (reports/, models/, data/),
so it always matches what your notebooks produced. Edit the STUDENT block below if needed.
"""
import json
from datetime import date
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_COLOR_INDEX, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

# ------------------------------------------------------------------ EDIT IF NEEDED
STUDENT = {
    "name": "Daniyal Murtaza",
    "id": "F2024266134",
    "course": "Machine Learning – CS446",
    "section": "Section V3",
    "teacher": "Sir Basam Ahmad",
    "university": "University of Management and Technology – C2, Johar Town, Lahore",
}
TITLE = "Lahore Smog Forecaster: Next-Day PM2.5 Prediction Using Machine Learning"
OUTPUT = "Lahore_Smog_Forecaster_Report.docx"
# --------------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent
import sys
sys.path.insert(0, str(ROOT))
from src.categories import CATEGORY_ORDER, COLORS  # noqa: E402

REP, FIG, MOD, DAT = ROOT / "reports", ROOT / "reports" / "figures", ROOT / "models", ROOT / "data"
FIG.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid")
SMOG = (10, 11, 12, 1)

# ------------------------------------------------------------------ load everything
clean = pd.read_csv(DAT / "processed" / "lahore_clean.csv", parse_dates=["date"])
train = pd.read_csv(DAT / "processed" / "train.csv", parse_dates=["target_date"])
test = pd.read_csv(DAT / "processed" / "test.csv", parse_dates=["target_date"])
comp = pd.read_csv(REP / "model_comparison.csv", index_col=0)
seas = pd.read_csv(REP / "seasonal_results.csv")
catacc = pd.read_csv(REP / "category_accuracy.csv", index_col=0)
cv = pd.read_csv(REP / "cv_results.csv", index_col=0)
gi = pd.read_csv(REP / "group_importance.csv", index_col=0).iloc[:, 0].sort_values(ascending=False)
imp = pd.read_csv(REP / "feature_importance.csv")
pred = pd.read_csv(REP / "test_predictions.csv", parse_dates=["date", "target_date"])
with open(MOD / "model_info.json") as f:
    info = json.load(f)
hz_path = REP / "horizon_results.csv"
hz = pd.read_csv(hz_path, index_col=0) if hz_path.exists() else None
raw_path = DAT / "raw" / "air_quality_historical.csv"
raw_rows = len(pd.read_csv(raw_path)) if raw_path.exists() else None

chosen = info["model_name"]
ML = [m for m in ["Linear Regression", "Random Forest", "XGBoost"] if m in comp.index]
BASE = [m for m in comp.index if m.startswith("Baseline")]
best_base = comp.loc[BASE, "MAE"].idxmin()
best_ml_test = comp.loc[ML, "MAE"].idxmin()
c_mae, c_rmse, c_r2 = comp.loc[chosen, ["MAE", "RMSE", "R2"]]
b_mae, b_rmse = comp.loc[best_base, ["MAE", "RMSE"]]
mae_gain = (b_mae - c_mae) / b_mae * 100
rmse_gain = (b_rmse - c_rmse) / b_rmse * 100

# ------------------------------------------------------------------ figures
def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=170, bbox_inches="tight")
    plt.close(fig)

fig, ax = plt.subplots(figsize=(10, 3.8))
ax.plot(clean["date"], clean["pm2_5"], color="lightgray", label="Daily PM2.5")
ax.plot(clean["date"], clean["pm2_5"].rolling(30, center=True).mean(), color="crimson", lw=2, label="30-day average")
ax.set_ylabel("PM2.5 (µg/m³)"); ax.set_title("Daily PM2.5 in Lahore"); ax.legend()
save(fig, "r_timeseries.png")

mon = clean.groupby(clean["date"].dt.month)["pm2_5"].mean()
fig, ax = plt.subplots(figsize=(7.5, 3.6))
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
ax.bar([MONTHS[m - 1] for m in mon.index], mon.values,
       color=["crimson" if m in SMOG else "steelblue" for m in mon.index])
ax.set_ylabel("PM2.5 (µg/m³)"); ax.set_title("Average PM2.5 by month (red = smog season, Oct–Jan)")
save(fig, "r_monthly.png")

fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
cols = ["lightgray" if str(i).startswith("Baseline") else "steelblue" for i in comp.index]
for ax, m in zip(axes, ["MAE", "RMSE"]):
    ax.barh(comp.index, comp[m], color=cols); ax.invert_yaxis(); ax.set_title(f"{m} (lower is better)")
    ax.set_xlabel("µg/m³")
save(fig, "r_models.png")

fig, ax = plt.subplots(figsize=(10, 3.9))
ax.plot(pred["target_date"], pred["actual"], color="black", lw=1.6, label="Actual PM2.5")
ax.plot(pred["target_date"], pred["forecast"], color="crimson", lw=1.3, label=f"{chosen} forecast")
ax.set_ylabel("PM2.5 (µg/m³)"); ax.set_title("Next-day forecast vs actual (test period)"); ax.legend()
fig.autofmt_xdate()
save(fig, "r_forecast.png")

labels = [c for c in CATEGORY_ORDER if c in set(pred["actual_category"]) | set(pred["forecast_category"])]
cm = pd.crosstab(pred["actual_category"], pred["forecast_category"]).reindex(index=labels, columns=labels, fill_value=0)
fig, ax = plt.subplots(figsize=(4.6, 3.8))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax)
ax.set_xlabel("Predicted category"); ax.set_ylabel("Actual category"); ax.set_title("Category confusion matrix")
ax.set_yticklabels(ax.get_yticklabels(), rotation=0)
save(fig, "r_confusion.png")

fig, ax = plt.subplots(figsize=(9, 3.2))
ax.barh(gi.index, gi.values, color="steelblue"); ax.invert_yaxis()
ax.set_xlabel("Increase in RMSE (µg/m³) when the group is shuffled")
save(fig, "r_importance.png")

# ------------------------------------------------------------------ facts used in the text
n_days, d0, d1 = len(clean), clean["date"].min(), clean["date"].max()
is_smog = clean["date"].dt.month.isin(SMOG)
smog_mean, rest_mean = clean.loc[is_smog, "pm2_5"].mean(), clean.loc[~is_smog, "pm2_5"].mean()
peak_row = clean.loc[clean["pm2_5"].idxmax()]
pct_bad = (clean["pm2_5"] > 55.4).mean() * 100
season_mae = seas[seas["Model"] == chosen].set_index("period")["MAE"]
smog_key = [k for k in season_mae.index if k.startswith("Smog")][0]
other_key = [k for k in season_mae.index if k.startswith("Other")][0]
haz = pred[pred["actual_category"] == "Hazardous"]
haz_recall = (haz["forecast_category"] == "Hazardous").mean() * 100 if len(haz) else float("nan")
exact = catacc.loc[chosen, "Exact category accuracy"]
within1 = catacc.loc[chosen, "Within one level"]
top_group = gi.index[0]
weather_group = [g for g in gi.index if g.startswith("Weather")][0]
dropped = (raw_rows - n_days) if raw_rows else None

try:
    mdl = joblib.load(MOD / "best_model.pkl")
    p = mdl.get_params()
    keys = {"Random Forest": ["n_estimators", "max_depth", "min_samples_leaf", "max_features"],
            "XGBoost": ["n_estimators", "learning_rate", "max_depth", "subsample", "colsample_bytree",
                        "min_child_weight", "reg_lambda"]}.get(chosen, [])
    best_params = ", ".join(f"{k} = {p[k]}" for k in keys if k in p) or "no tuned settings"
except Exception:
    best_params = "see notebook 03"

# ------------------------------------------------------------------ document helpers
doc = Document()
sec = doc.sections[0]
sec.left_margin = sec.right_margin = Inches(1)
sec.top_margin = sec.bottom_margin = Inches(1)

normal = doc.styles["Normal"]
normal.font.name, normal.font.size = "Calibri", Pt(11)
normal.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
normal.paragraph_format.space_after = Pt(6)
normal.paragraph_format.line_spacing = 1.15
for name, size in [("Heading 1", 16), ("Heading 2", 13), ("Heading 3", 11.5)]:
    st = doc.styles[name]
    st.font.name, st.font.size, st.font.bold = "Calibri", Pt(size), True
    st.font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
    st.paragraph_format.space_before, st.paragraph_format.space_after = Pt(14 if name == "Heading 1" else 10), Pt(6)
    st.paragraph_format.keep_with_next = True

counters = {"fig": 0, "tab": 0}

def para(text, bold=False, italic=False, align=None, size=None, after=None):
    p = doc.add_paragraph()
    r = p.add_run(text); r.bold, r.italic = bold, italic
    if size: r.font.size = Pt(size)
    if align: p.alignment = align
    if after is not None: p.paragraph_format.space_after = Pt(after)
    return p

def bullets(items):
    for t in items:
        doc.add_paragraph(t, style="List Bullet")

def caption(kind, text):
    counters[kind] += 1
    label = "Figure" if kind == "fig" else "Table"
    p = para(f"{label} {counters[kind]}: {text}", italic=True, size=9.5, align=WD_ALIGN_PARAGRAPH.CENTER, after=10)
    return p

def figure(path, width, text):
    doc.add_picture(str(path), width=Inches(width))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.paragraphs[-1].paragraph_format.keep_with_next = True
    caption("fig", text)

def shade(cell, hex_fill):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), hex_fill)
    tcPr.append(shd)

def table(df, text, widths=None, decimals=2, highlight_row=None):
    caption_first = para("", after=2)       # table captions go above tables
    counters["tab"] += 1
    r = caption_first.add_run(f"Table {counters['tab']}: {text}"); r.italic = True; r.font.size = Pt(9.5)
    caption_first.alignment = WD_ALIGN_PARAGRAPH.CENTER
    caption_first.paragraph_format.keep_with_next = True
    t = doc.add_table(rows=1, cols=len(df.columns))
    t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, c in enumerate(df.columns):
        cell = t.rows[0].cells[i]; cell.text = ""
        run = cell.paragraphs[0].add_run(str(c)); run.bold = True; run.font.size = Pt(9.5)
        shade(cell, "D9E2F3")
    for row in df.itertuples(index=False):
        cells = t.add_row().cells
        for i, v in enumerate(row):
            txt = f"{v:.{decimals}f}" if isinstance(v, (float, np.floating)) else str(v)
            cells[i].text = ""
            run = cells[i].paragraphs[0].add_run(txt); run.font.size = Pt(9.5)
            if highlight_row is not None and str(row[0]) == highlight_row:
                run.bold = True; shade(cells[i], "E2F0D9")
    if widths:
        t.autofit = False
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Inches(w)
    doc.add_paragraph().paragraph_format.space_after = Pt(4)

def add_page_number(paragraph):
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run()
    for kind, txt in (("begin", None), ("instr", " PAGE "), ("end", None)):
        if kind == "instr":
            el = OxmlElement("w:instrText"); el.set(qn("xml:space"), "preserve"); el.text = txt
        else:
            el = OxmlElement("w:fldChar"); el.set(qn("w:fldCharType"), kind)
        run._r.append(el)

add_page_number(sec.footer.paragraphs[0])

# ------------------------------------------------------------------ title page
for _ in range(3): para("", after=12)
para(STUDENT["university"], bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, size=13, after=18)
para(STUDENT["course"], align=WD_ALIGN_PARAGRAPH.CENTER, size=13, after=2)
para(STUDENT["section"], align=WD_ALIGN_PARAGRAPH.CENTER, size=12, after=36)
para("Final Project Report", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, size=15, after=10)
para(TITLE, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, size=20, after=40)
para(f"Submitted by: {STUDENT['name']}", align=WD_ALIGN_PARAGRAPH.CENTER, size=12, after=2)
para(f"Registration No.: {STUDENT['id']}", align=WD_ALIGN_PARAGRAPH.CENTER, size=12, after=18)
para(f"Submitted to: {STUDENT['teacher']}", align=WD_ALIGN_PARAGRAPH.CENTER, size=12, after=18)
para(date.today().strftime("%d %B %Y"), align=WD_ALIGN_PARAGRAPH.CENTER, size=12)
doc.add_page_break()

# ------------------------------------------------------------------ 1. Abstract
doc.add_heading("Abstract", level=1)
if mae_gain > 0:
    result_sentence = (f"On a held-out later period the selected {chosen} model reached a mean absolute error of "
                       f"{c_mae:.1f} µg/m³ (R² = {c_r2:.2f}), which is {mae_gain:.1f}% lower than the best simple "
                       f"baseline ({best_base.replace('Baseline ', '').split(': ')[-1].lower()}).")
else:
    result_sentence = (f"On a held-out later period the selected {chosen} model reached a mean absolute error of "
                       f"{c_mae:.1f} µg/m³ (R² = {c_r2:.2f}), which did not improve on the best simple baseline "
                       f"({b_mae:.1f} µg/m³), showing how strong persistence is for this problem.")
para(f"Lahore suffers severe air pollution every year, especially from October to January. This project builds a "
     f"machine learning system that forecasts the next day's PM2.5 concentration in Lahore from recent pollution, "
     f"weather and seasonal information, and converts the forecast into a health category with simple advice. "
     f"Daily data from {d0:%d %B %Y} to {d1:%d %B %Y} ({n_days:,} days) were cleaned, merged with weather data, and "
     f"turned into {len(info['features'])} time-series features. Linear Regression, Random Forest and XGBoost were "
     f"compared with simple baselines using a strict time-based split. {result_sentence} The system is delivered "
     f"as an interactive Streamlit dashboard.")

# ------------------------------------------------------------------ 2. Introduction
doc.add_heading("1. Introduction", level=1)
doc.add_heading("1.1 Problem statement", level=2)
para("Lahore faces severe air pollution every year, especially during the smog season from October to January. "
     "Fine particulate matter (PM2.5) is the most harmful pollutant because it enters the lungs and bloodstream and "
     "causes respiratory and heart problems. Most people learn about dangerous air quality only after it has arrived, "
     "leaving little time to protect children, elderly family members and people with asthma.")
doc.add_heading("1.2 Objectives", level=2)
bullets([
    "Forecast the next day's PM2.5 level in Lahore from recent pollution and weather data.",
    "Compare several machine learning models against simple baselines to measure the real improvement from ML.",
    "Convert the forecast into a health category (Good, Moderate, Unhealthy, Hazardous) with short advice.",
    "Identify which factors influence PM2.5 most.",
    "Deliver the result as an interactive dashboard for non-technical users.",
])

# ------------------------------------------------------------------ 3. Dataset
doc.add_heading("2. Dataset and Preprocessing", level=1)
doc.add_heading("2.1 Data sources", level=2)
para(f"Air quality data come from the open dataset “Air Quality Dataset for Lahore” (Zenodo), which provides daily "
     f"PM2.5, PM10, carbon monoxide, nitrogen dioxide, sulphur dioxide, ozone, aerosol optical depth, dust and UV index "
     f"values. These values are retrieved from the Open-Meteo Air Quality service using the CAMS global model, so they "
     f"are model-based daily estimates for Lahore rather than readings from one physical sensor. Daily weather "
     f"(temperature, humidity, wind speed, pressure and precipitation) was downloaded from the Open-Meteo Historical "
     f"Weather API for Lahore's coordinates as hourly values and aggregated to daily mean, maximum, minimum or total.")
doc.add_heading("2.2 Cleaning and merging", level=2)
steps = [
    "Dates were parsed, sorted and checked for duplicates; every calendar day appears exactly once.",
    (f"The first {dropped} day(s) had no PM2.5 value and were removed, so the usable series starts on {d0:%d %B %Y}."
     if dropped is not None else "Leading days with no PM2.5 value were removed."),
    "Short gaps (up to three days) were filled by time interpolation. No long gaps were found.",
    "Air quality and weather were merged by date, and the merged data were checked for missing values and impossible (negative) values.",
    "Very high PM2.5 days were kept. They are real smog episodes, which are exactly what the system must forecast.",
]
bullets(steps)
doc.add_heading("2.3 Exploratory findings", level=2)
para(f"PM2.5 averages {clean['pm2_5'].mean():.1f} µg/m³ over the whole period and peaks at {peak_row['pm2_5']:.0f} µg/m³ "
     f"on {peak_row['date']:%d %B %Y}. The seasonal pattern is very strong: the October–January average is "
     f"{smog_mean:.1f} µg/m³ compared with {rest_mean:.1f} µg/m³ for the rest of the year. "
     f"{pct_bad:.0f}% of all days exceed 55.4 µg/m³, the upper limit of the Moderate category used in this project.")
figure(FIG / "r_timeseries.png", 6.2, "Daily PM2.5 in Lahore with a 30-day average.")
figure(FIG / "r_monthly.png", 4.8, "Average PM2.5 by month; the smog season (October–January) is shown in red.")

# ------------------------------------------------------------------ 4. Methodology
doc.add_heading("3. Methodology", level=1)
doc.add_heading("3.1 Task definition", level=2)
para("The task is supervised regression: using everything known at the end of today, predict the average PM2.5 of "
     "tomorrow. The target variable is therefore tomorrow's PM2.5 value.")
doc.add_heading("3.2 Feature engineering", level=2)
para(f"{len(info['features'])} features were created. Every feature at day t uses only information from day t or earlier. "
     f"Correctness checks in the code confirm that the target equals the next day's real value, that lag features equal the "
     f"values of earlier days, and that rolling averages use only past days. The AQI columns supplied with the dataset were "
     f"not used, because they are calculated from PM2.5 and the other pollutants and would only duplicate information.")
feat_table = pd.DataFrame({
    "Group": ["Today's pollutants", "Today's weather", "PM2.5 lags", "Rolling statistics", "Trend", "Calendar and season"],
    "Features": ["PM2.5, PM10, CO, NO2, SO2, ozone, aerosol optical depth, dust, UV index",
                 "Mean/max/min temperature, humidity, wind speed, pressure, precipitation",
                 "PM2.5 of 1, 2, 3 and 7 days ago",
                 "3, 7 and 14-day PM2.5 average; 7-day standard deviation",
                 "Change since yesterday; 3-day average wind speed and humidity",
                 "Month, day of week, day of year (sine/cosine), smog-season flag"],
})
table(feat_table, "Feature groups used by the models.", widths=[1.6, 4.9])
doc.add_heading("3.3 Time-based train/test split", level=2)
para(f"The data were not shuffled. Rows whose target day is before {pd.Timestamp(info['test_period'][0]):%d %B %Y} form the "
     f"training set ({len(train):,} days, {len(train)/(len(train)+len(test)):.0%}); the remaining rows form the test set "
     f"({len(test):,} days, {len(test)/(len(train)+len(test)):.0%}) covering {info['test_period'][0]} to {info['test_period'][1]}. "
     f"The test period contains a complete smog season, so performance is measured when pollution is worst. "
     f"The test set was used only for final evaluation.")
doc.add_heading("3.4 Baselines", level=2)
bullets(["Yesterday's value: tomorrow's PM2.5 is assumed equal to today's.",
         "7-day average: tomorrow's PM2.5 is assumed equal to the average of the last seven days.",
         "Monthly average: tomorrow's PM2.5 is assumed equal to the training-period average for that calendar month."])
doc.add_heading("3.5 Models and tuning", level=2)
para("Three models were trained: Linear Regression (with standardised inputs), Random Forest and XGBoost. Hyperparameters of "
     "Random Forest and XGBoost were tuned with randomised search using time-series cross-validation with five expanding "
     "folds inside the training period, scored by RMSE. The final model type was selected by cross-validation RMSE on the "
     "training period only, so the test set did not influence the choice.")
cvt = cv.reset_index(); cvt.columns = ["Model", "Cross-validation RMSE (µg/m³)"]
table(cvt, "Cross-validation results on the training period.", widths=[3.0, 3.0], highlight_row=chosen)
para(f"The selected model was {chosen}. Its tuned settings were: {best_params}.")
doc.add_heading("3.6 Evaluation metrics", level=2)
bullets(["MAE (mean absolute error): the average size of the error in µg/m³.",
         "RMSE (root mean squared error): similar to MAE but penalises large misses more, which matters for smog spikes.",
         "R²: the share of the variation in PM2.5 explained by the model.",
         "Category accuracy: how often the predicted health category equals the actual one."])
doc.add_heading("3.7 Health categories", level=2)
para("Forecasts are mapped to four categories, a simplified grouping of the US EPA PM2.5 breakpoints. The grouping was "
     "chosen because with the standard EPA levels almost all Lahore days fall into a single category, which would make "
     "category accuracy uninformative.")
cat_table = pd.DataFrame({
    "Category": CATEGORY_ORDER,
    "PM2.5 (µg/m³)": ["up to 12.0", "12.1 – 55.4", "55.5 – 150.4", "150.5 and above"],
    "Based on US EPA level": ["Good", "Moderate and Unhealthy for Sensitive Groups", "Unhealthy", "Very Unhealthy and Hazardous"],
})
table(cat_table, "Health categories used in this project.", widths=[1.3, 1.6, 3.6])

# ------------------------------------------------------------------ 5. Results
doc.add_heading("4. Results", level=1)
doc.add_heading("4.1 Model comparison", level=2)
ct = comp.reset_index(); ct.columns = ["Model", "MAE", "RMSE", "R²"]
table(ct.round({"MAE": 2, "RMSE": 2, "R²": 3}), f"Test-period results ({info['test_period'][0]} to {info['test_period'][1]}).",
      widths=[3.0, 1.1, 1.1, 1.1], highlight_row=chosen, decimals=2)
if mae_gain > 0:
    txt = (f"The selected {chosen} model reduced MAE by {mae_gain:.1f}% and RMSE by {rmse_gain:.1f}% compared with the best "
           f"baseline ({best_base}). ")
else:
    txt = (f"The selected {chosen} model did not improve on the best baseline ({best_base}): its MAE was {c_mae:.2f} "
           f"against {b_mae:.2f}. This shows how persistent PM2.5 is from one day to the next. ")
if best_ml_test != chosen:
    gap = comp.loc[chosen, "MAE"] - comp.loc[best_ml_test, "MAE"]
    txt += (f"On the test set {best_ml_test} scored a lower MAE ({comp.loc[best_ml_test, 'MAE']:.2f}); however, the model type "
            f"was selected using cross-validation on the training period to avoid choosing a model by looking at the test "
            f"data. The difference in MAE is {abs(gap):.2f} µg/m³.")
else:
    txt += "The model chosen by cross-validation also had the lowest MAE among the machine learning models on the test set."
para(txt)
figure(FIG / "r_models.png", 6.3, "MAE and RMSE of all models and baselines on the test period.")
figure(FIG / "r_forecast.png", 6.3, f"Actual and forecast next-day PM2.5 for the {chosen} model on the test period.")

doc.add_heading("4.2 Winter smog months versus the rest of the year", level=2)
sp = seas.pivot(index="Model", columns="period", values="MAE").reset_index()
sp.columns.name = None
table(sp, "MAE (µg/m³) in smog-season months (Oct–Jan) and other months.", widths=[3.0, 1.7, 1.7], decimals=2, highlight_row=chosen)
para(f"For the {chosen} model the MAE is {season_mae[smog_key]:.1f} µg/m³ in the smog season and {season_mae[other_key]:.1f} µg/m³ "
     f"in other months, a ratio of {season_mae[smog_key] / season_mae[other_key]:.1f}. Forecasting is harder in the smog season "
     f"because concentrations are higher and change more sharply.")

doc.add_heading("4.3 Health category accuracy", level=2)
para(f"The {chosen} model predicted the exact health category on {exact*100:.1f}% of test days, and was within one category on "
     f"{within1*100:.1f}% of days. "
     + (f"Of the {len(haz)} truly Hazardous days, {haz_recall:.0f}% were forecast as Hazardous, so the most severe episodes "
        f"are the hardest to anticipate." if len(haz) else ""))
figure(FIG / "r_confusion.png", 3.8, "Confusion matrix of actual versus predicted health categories (test period).")

doc.add_heading("4.4 Which factors drive the forecast", level=2)
gt = gi.reset_index(); gt.columns = ["Feature group", "Increase in RMSE when shuffled (µg/m³)"]
table(gt, "Group permutation importance on the test period.", widths=[4.2, 2.3], decimals=2)
w_val = gi[weather_group]
weather_note = (f"Shuffling the weather variables changed RMSE by only {w_val:.2f} µg/m³, so the model made little use of them "
                f"beyond the pollution history. One possible reason is that daily pollution values already reflect recent weather."
                if w_val < 0.5 else
                f"Shuffling the weather variables increased RMSE by {w_val:.2f} µg/m³, so weather adds useful information.")
para(f"The most important group was “{top_group}” (RMSE rose by {gi.iloc[0]:.1f} µg/m³ when it was shuffled). {weather_note} "
     f"Features are grouped because the PM2.5 history features are strongly related to each other.")
figure(FIG / "r_importance.png", 5.6, "Importance of feature groups for the selected model.")

if hz is not None:
    doc.add_heading("4.5 Extension: 3-day forecast", level=2)
    para("As an extension, separate models with the same settings were trained to forecast PM2.5 one, two and three days "
         "ahead. They were compared with a baseline that assumes PM2.5 stays the same as today.")
    h = hz.reset_index()[["Horizon (days ahead)", "Model MAE", "Baseline MAE", "MAE improvement %", "Model R2", "Category accuracy %"]]
    h.columns = ["Days ahead", "Model MAE", "Baseline MAE", "MAE improvement (%)", "R²", "Category accuracy (%)"]
    h["Days ahead"] = h["Days ahead"].astype(int)
    table(h, "Test-period results for 1 to 3 days ahead.", widths=[0.9, 1.0, 1.1, 1.3, 0.8, 1.4], decimals=2)
    first, last = hz.iloc[0], hz.iloc[-1]
    para(f"Error grows with the forecast distance: MAE rises from {first['Model MAE']:.1f} µg/m³ at one day to "
         f"{last['Model MAE']:.1f} µg/m³ at three days, and category accuracy falls from {first['Category accuracy %']:.0f}% to "
         f"{last['Category accuracy %']:.0f}%. The dashboard shows the likely range of each forecast, which widens with distance.")
    if (FIG / "horizon_comparison.png").exists():
        figure(FIG / "horizon_comparison.png", 6.3, "Forecast error by horizon and the 3-day-ahead forecast on the test period.")

# ------------------------------------------------------------------ 6. Dashboard
doc.add_heading("5. Interactive Dashboard", level=1)
para("The system is delivered as a Streamlit web application with four pages.")
shots = [("forecast", "Forecast", "Shows the measured PM2.5, the next-day forecast with its health category, a likely range, "
          "health advice and, for the extension, a 3-day outlook. Selecting a past day clearly labels whether the day was in the "
          "training period or the unseen test period."),
         ("history", "History", "Shows the PM2.5 trend with a date slider, the monthly pattern, days per health category and a "
          "comparison of the four smog seasons."),
         ("performance", "Model performance", "Compares the models and baselines, smog-season error, category accuracy, a "
          "confusion matrix and the stated limitations."),
         ("drivers", "Drivers and what-if", "Shows which groups of information the model relies on and lets the user enter "
          "custom conditions to obtain a forecast.")]
for key, name, desc in shots:
    doc.add_heading(name, level=3)
    para(desc)
    img = REP / "screenshots" / f"{key}.png"
    if img.exists():
        figure(img, 6.0, f"Dashboard page: {name}.")
    else:
        p = doc.add_paragraph(); r = p.add_run(f"[Insert screenshot of the {name} page here]")
        r.font.highlight_color = WD_COLOR_INDEX.YELLOW

# ------------------------------------------------------------------ 7. Limitations
doc.add_heading("6. Limitations and Future Work", level=1)
lim = [
    f"The air quality values are CAMS model-based estimates for Lahore, not measurements from one ground sensor, so the forecasts inherit any bias of that source.",
    f"The dataset ends on {d1:%d %B %Y}. The dashboard therefore cannot issue a live forecast for the current day; it forecasts from the latest day in the data. A live data feed would be needed for real-time use.",
    (f"Very severe episodes are the hardest to forecast: only {haz_recall:.0f}% of Hazardous days in the test period were predicted as Hazardous." if len(haz) else "Very severe episodes are the hardest to forecast."),
    f"Forecasts are only a few days ahead, and PM2.5 is highly persistent, so a simple baseline is already strong; the machine learning gain is real but moderate.",
    "The test period contains one smog season, so the seasonal results rest on limited data.",
    "The health categories are a project-specific grouping of the US EPA breakpoints; they are informational and not official health advice.",
]
bullets(lim)
para("Possible future work: connecting a live data source, adding SHAP explanations for individual forecasts, a classifier that "
     "predicts whether tomorrow will be unhealthy, using forecast weather as an input, and testing on more smog seasons as data accumulate.")

# ------------------------------------------------------------------ 8. Conclusion
doc.add_heading("7. Conclusion", level=1)
para(f"This project built an end-to-end machine learning system for forecasting next-day PM2.5 in Lahore. Using a strict "
     f"time-based evaluation, the selected {chosen} model achieved an MAE of {c_mae:.1f} µg/m³ and an R² of {c_r2:.2f} on a "
     f"held-out period, and {exact*100:.0f}% exact health-category accuracy. "
     + ("It improved on the best simple baseline, " if mae_gain > 0 else "It did not beat the best simple baseline, ")
     + f"while the analysis confirmed a strong smog-season effect and showed that recent PM2.5 history is the most important "
     f"information for the forecast. The results are delivered through an interactive dashboard that gives a forecast, a health "
     f"category, advice and an honest account of the model's limits.")

# ------------------------------------------------------------------ References
doc.add_heading("References", level=1)
refs = [
    "Kulkarni, N. (2026). Air Quality Dataset for Lahore [Data set]. Zenodo. https://zenodo.org/records/18673725",
    "Zippenfenig, P. (2023). Open-Meteo.com Weather API [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.7970649",
    "Open-Meteo. Air Quality API and Historical Weather API documentation. https://open-meteo.com/",
    "Copernicus Atmosphere Monitoring Service (CAMS). Global atmospheric composition forecasts. https://atmosphere.copernicus.eu/",
    "U.S. Environmental Protection Agency (2018). Technical Assistance Document for the Reporting of Daily Air Quality – the Air Quality Index (AQI). EPA-454/B-18-007.",
    "Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. Journal of Machine Learning Research, 12, 2825–2830.",
    "Chen, T. and Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, 785–794.",
    "Breiman, L. (2001). Random Forests. Machine Learning, 45(1), 5–32.",
    "Streamlit Inc. Streamlit documentation. https://docs.streamlit.io/",
]
for i, r in enumerate(refs, 1):
    para(f"[{i}] {r}", size=10, after=3)

doc.save(ROOT / OUTPUT)
print("Report saved:", (ROOT / OUTPUT).resolve())
print("Figures saved in:", FIG.resolve())
