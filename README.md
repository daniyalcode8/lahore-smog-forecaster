# Lahore Smog Forecaster

Forecasts **tomorrow's PM2.5** in Lahore (and the next 3 days) from recent pollution, weather and season, converts the
forecast into a health category (Good / Moderate / Unhealthy / Hazardous) with simple advice, and presents it in an
interactive Streamlit dashboard.

Course project: Machine Learning (CS446), University of Management and Technology, Lahore.

## What is inside

| Folder / file | Purpose |
|---|---|
| `app.py` | The Streamlit dashboard (4 pages) |
| `notebooks/01_data_preparation.ipynb` | Load, clean and merge air quality and weather data, exploratory plots |
| `notebooks/02_features_and_baselines.ipynb` | Feature engineering, time-based split, baseline models |
| `notebooks/03_models_and_evaluation.ipynb` | Linear Regression, Random Forest, XGBoost, tuning, evaluation, feature importance, saving models |
| `notebooks/04_three_day_forecast.ipynb` | Extension: 1, 2 and 3-day-ahead forecasts |
| `src/` | Reusable code: features, evaluation metrics, health categories |
| `data/` | Raw and cleaned data |
| `models/` | Saved trained models |
| `reports/` | Result tables and figures used by the dashboard and the report |
| `generate_report.py` | Builds the Word project report from the saved results |
| `prepare_deploy.py` | Pins library versions and checks files before deployment |

## Data

* **Air quality:** *Air Quality Dataset for Lahore* (Zenodo, https://zenodo.org/records/18673725), 2022-08-01 to 2026-02-18.
  Values come from the Open-Meteo Air Quality service (CAMS global model), so they are model-based daily estimates.
* **Weather:** Open-Meteo Historical Weather API (downloaded by notebook 01).

## Run the dashboard

```
python -m venv venv
venv\Scripts\activate            (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt
streamlit run app.py
```

The dashboard opens at http://localhost:8501. The trained models and results are already included in the project.

## Re-run the whole project from scratch

```
pip install -r requirements-dev.txt
```

Then run the notebooks **in order** (01, 02, 03, 04) in VS Code or Jupyter, then:

```
streamlit run app.py
python generate_report.py
```

## Method in brief

* **Task:** predict the next day's PM2.5 from everything known today (regression).
* **Features:** 33 features: today's pollutants and weather, PM2.5 lags (1, 2, 3, 7 days), rolling averages, trend, calendar and season.
* **Validation:** strict time-based split (train before 1 June 2025, test after) so the model is always tested on the future;
  model type chosen by time-series cross-validation on the training period only.
* **Baselines:** yesterday's value, 7-day average, monthly average.
* **Metrics:** MAE, RMSE, R², error in smog season versus other months, and health-category accuracy.

## Limitations

* Air quality values are model-based estimates, not readings from one ground sensor.
* The dataset ends on 18 February 2026, so the dashboard forecasts from the latest day in the data; a live data feed would be
  needed for real-time use.
* Very severe (Hazardous) days are the hardest to forecast.
* The tool is informational and not official health advice.

## Deploy (free) on Streamlit Community Cloud

1. Run `python prepare_deploy.py` and note the Python version it prints.
2. Create a free GitHub account and a new **empty** repository (for example `lahore-smog-forecaster`).
3. Upload the project (everything except the `venv` folder). With git installed:
   ```
   git init
   git add .
   git commit -m "Lahore Smog Forecaster"
   git branch -M main
   git remote add origin https://github.com/YOUR-USERNAME/lahore-smog-forecaster.git
   git push -u origin main
   ```
4. Go to https://share.streamlit.io, sign in with GitHub, click **New app**, choose the repository, branch `main` and the
   main file path `app.py`.
5. Open **Advanced settings** and select the **same Python version** as step 1 (it cannot be changed after deploying
   without deleting and redeploying the app). Click **Deploy**.
