# Electricity Demand Forecasting Using Time Series and Machine Learning

**Iran · 24-hour horizon · 810 evaluation days**

At the end of each day, estimate all 24 hourly demand values for the next day. The model uses past demand profiles and calendar features, including Friday and an approximate Nowruz window.

![Iran electricity demand in the first week of January 2020](results/week.svg)

## Historical evaluation

| Method | MAE | RMSE | MAPE |
|---|---:|---:|---:|
| Same hour last week | 1,583.32 | 2,298.68 | 3.958% |
| Ridge regression | 644.04 | 902.62 | 1.615% |

Ridge reduced mean absolute error by 59.3%. These figures describe historical performance on 19,438 valid hours. The weekly baseline uses the same cleaned history. [Metrics](results/metrics.csv) · [Errors by hour](results/hourly_mae.csv) · [Monthly means](results/monthly_means.csv)

## Data and scope

Source: [IranPowerConsum Train and Test, rezanbt](https://github.com/rezanbt/iran-power-electricity-prediction/tree/17cfb21c80665e8503db526f38072778bbc09a5a). The upstream label identifies Iran. Geographic aggregation, original metering authority, timezone and units are undocumented. We preserve source timestamps and report absolute errors in source units. Raw files are downloaded separately.

- Trim incomplete boundary days. Check for duplicate or missing hours. Use 22 March 2011 through 31 December 2019 as training history.
- Flag nonpositive values and observations outside 0.5–1.8 times the median positive value at the same hour in the preceding four weeks. Fill history using that median or the preceding reading. Seven training and two test readings were flagged. The filter can remove genuine extremes.
- Fit 24 ridge outputs with penalty 10 using prior daily profiles at lags 1, 2, 7 and 14, weekday indicators, annual sine/cosine terms and March 20–April 2. Standardize on training rows only.
- Hold weights fixed from January 2020 through March 20, 2022. Update inputs every day using prior observations. Exclude flagged targets from scoring. The [weekday profile](results/weekday_profiles.csv) summarizes the full cleaned series for exploration only.
- Refit through the last complete day for the [March 21, 2022 example](results/next_day.csv). This is a historical forecast. Current forecasts require updated readings and validation.

## Run locally

Use Python 3.11+ from the repository root.

    python -m pip install -r requirements.txt
    python src/prepare.py
    python src/forecast.py

## خلاصه فارسی

مدل با استفاده از تاریخچهٔ مصرف برق ایران، روز هفته، چرخهٔ سالانه و بازهٔ تقریبی نوروز، مصرف ۲۴ ساعت روز بعد را پیش‌بینی می‌کند. میانگین خطای درصدی مطلق در آزمون تاریخی حدود ۱٫۶۲ درصد بود. منبع، واحد اندازه‌گیری و پوشش دقیق شبکه را مشخص نکرده است. پیش‌بینی نمونه مربوط به اول فروردین ۱۴۰۱ است.

## Author

Romina Shokouhyniaky

## Copyright

Copyright © 2026 Romina Shokouhyniaky. All rights reserved.

[Scope and third-party materials](COPYRIGHT.md)
