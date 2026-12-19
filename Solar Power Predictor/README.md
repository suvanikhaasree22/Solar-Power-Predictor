# Solar Power Predictor

Forecasts tomorrow's solar irradiance from NASA weather data, then converts it into estimated rooftop energy and avoided CO₂.

**Live dashboard:** https://YOUR-USERNAME.github.io/solar-power-predictor/

![Dashboard preview](dashboard-preview.png)

## Why this project

Solar output swings with the weather, which makes it hard for a campus or a grid operator to plan around. A next-day forecast of sunshine lets them schedule loads and storage ahead of time. This project builds that forecast end to end: data, models, evaluation and a dashboard.

## Data

- Source: [NASA POWER](https://power.larc.nasa.gov/) daily point data, 1 Jan 2019 to 31 Dec 2024 (2,192 days).
- Site: 10.99°N, 77.29°E (South India). Change `LAT` and `LON` in `fetch_data.py` to use another location.
- Variables: solar irradiance (kWh/m²/day), temperature, humidity, wind speed, rainfall.

## Method

- **Target:** irradiance on the next day.
- **Features:** today's weather, irradiance from the previous 3 days, and time of year (sine and cosine of day number).
- **Split:** trained on 2019–2023, tested on 2024. The split is by time, so the model never sees the future.
- **Models:** a persistence baseline (tomorrow = today), Linear Regression, and Random Forest (300 trees).

## Results (2024 test year)

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Persistence (tomorrow = today) | 0.595 | 0.781 | 0.574 |
| Linear Regression | 0.560 | 0.714 | 0.644 |
| **Random Forest** | **0.558** | **0.702** | **0.655** |

Errors are in kWh/m²/day. The Random Forest lowers MAE by 6% and RMSE by 10% compared with the baseline.

- Today's irradiance accounts for about 58% of the forecast. Humidity and time of year come next.
- For a 100 m² rooftop system (18% efficiency, 75% performance ratio), 2024 irradiance gives about **25.7 MWh** of energy and **18.4 tCO₂** avoided, using the India grid factor of 0.716 tCO₂/MWh (CEA CO₂ Baseline Database v19, FY2022-23).

## Limitations

- The model follows the seasons well but under-predicts sudden cloudy days, because it only sees yesterday's and today's weather.
- The gain over the persistence baseline is modest. Adding cloud cover or a weather-forecast feed is the most promising next step.
- Panel output is an estimate from assumed area, efficiency and performance ratio, not measured data from a real installation.

## Run it yourself

```
pip install -r requirements.txt
python fetch_data.py     # downloads solar_data.csv
python train.py          # trains models, writes results.csv, predictions.csv, importance.csv and plots
```

Open `index.html` in a browser to see the dashboard.

## Files

| File | What it is |
|---|---|
| `fetch_data.py` | Downloads the NASA POWER data |
| `train.py` | Builds features, trains and compares the models |
| `solar_data.csv` | Downloaded dataset |
| `results.csv`, `predictions.csv`, `importance.csv` | Model outputs |
| `forecast.png`, `importance.png` | Plots from training |
| `index.html` | Interactive dashboard (Chart.js) |

## Tech

Python, pandas, scikit-learn, matplotlib, Chart.js, NASA POWER API.
