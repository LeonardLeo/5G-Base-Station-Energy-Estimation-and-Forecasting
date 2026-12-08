# 5G Base Station Energy Estimation and Forecasting

At a six-hour horizon, the boosted model forecasts energy considerably better than repeating the last recorded value. At 24 hours, that simple rule is much harder to beat. The difference is worth examining in a network where load varies throughout the day and readings are not available at every station and timestamp.

The Energy Operations Lab compares forecasts, estimates at unfamiliar stations and the relationship between recorded operating conditions and energy. It uses 92,629 observations from 923 base stations between 1 and 8 January 2023.

![Energy Operations Lab showing the one-hour forecast, model comparison and load-band errors](docs/screenshots/forecast-desktop.jpg)

## Open the report

Download or clone the repository and open `operations/index.html` in a browser. The report includes its recorded aggregate results and does not require a server, Python installation, external API or the source CSV to explore them.

Choose a forecast horizon and model, inspect an hourly aggregate using the slider or chart, and switch between the shared and horizon-specific metrics populations. The Stations and Operating profile workspaces provide separate experiments. The export button saves the aggregate numerical results as JSON.

[24-hour forecast](docs/screenshots/forecast-24h.jpg) | [Station transfer](docs/screenshots/transfer-desktop.jpg) | [Operating profile](docs/screenshots/operating-desktop.jpg)

Mobile: [Forecast profile](docs/screenshots/forecast-mobile.jpg) | [Model comparison](docs/screenshots/forecast-mobile-models.jpg) | [Operating matrix](docs/screenshots/operating-mobile.jpg). Detail tabs keep the individual views compact.

## Forecasting at three horizons

I matched each target observation to the same station at exactly one, six or 24 hours earlier. Missing hours are not filled by substituting the nearest reading. The models receive the preceding energy, load, ESMODE and transmission-power measurements, along with known calendar features. Persistence simply repeats the energy at the corresponding forecast origin.

The first 60% of distinct source timestamps define the training period, the next 20% define validation and the final 20% define testing. I also leave a horizon-specific gap before the validation and test origins: training labels must be available before the first origin of the relevant evaluation. Validation targets used for model selection must precede the earliest possible test origin.

Only 1,733 of the 9,680 final-period rows have exact preceding readings at all three horizons. The shared population allows the forecasting methods to be compared on identical targets, rather than comparing errors from different sets of stations and times.

| Horizon | All eligible test rows | Persistence RMSE (shared) | Linear RMSE (shared) | Boosting RMSE (shared) | Selected on validation |
| --- | ---: | ---: | ---: | ---: | --- |
| 1h | 4,565 | 2.361 | 2.294 | 2.165 | Histogram boosting |
| 6h | 5,065 | 5.783 | 5.083 | 4.136 | Histogram boosting |
| 24h | 6,320 | 2.558 | 2.495 | 2.901 | Linear regression |

Histogram gradient boosting reduces shared-cohort RMSE by 8.3% at one hour and 28.5% at six hours relative to persistence. Linear regression gives a much smaller reduction at 24 hours (2.5%). The 24-hour persistence baseline also performs better than the six-hour baseline on the common population, consistent with daily recurring patterns. A single week cannot establish that these patterns will persist.

The application also reports MAE and signed bias on both populations. At the one-hour horizon, the selected model's MAE is 0.52 for the low preceding-load group and 2.01 for the high-load group. Persistence actually has lower MAE in the low-load group. The group thresholds come from the training-period load terciles.

Hourly charts use the shared target population and only show buckets with at least 20 observations. The time series displays means, whereas error measures are computed from individual predictions before aggregation. The chart and load-group results remain on the shared population even when the metrics table switches to the wider horizon-specific population.

## Energy estimation at unseen stations

![Station transfer experiment and load-band errors](docs/screenshots/transfer-desktop.jpg)

Here the question changes from forecasting future consumption to estimating consumption from operating measurements at unfamiliar stations. I hold out 185 stations at a time using three group splits, each with 738 training stations. The station identifier itself is not a feature.

| Split seed | Test rows | Global mean RMSE | Linear RMSE | Boosting RMSE |
| ---: | ---: | ---: | ---: | ---: |
| 17 | 18,028 | 14.228 | 9.964 | 5.358 |
| 42 | 18,239 | 14.720 | 9.866 | 4.739 |
| 71 | 18,277 | 14.107 | 9.891 | 5.092 |

Boosting improves on the global mean and linear regression in each split. Its RMSE ranges from 4.739 to 5.358. These splits may contain overlapping held-out stations and are not independent confidence-interval samples. No chronological generalisation is implied. The load-band panel uses the fixed seed-42 split and training-station-derived thresholds.

## Operating conditions

![Operating matrix filtered to non-zero recorded ESMODE values](docs/screenshots/operating-desktop.jpg)

The operating matrix groups records by training-derived quartile cut points for load and transmission power. Duplicate boundaries are removed. Each visible cell reports mean energy and its record count; selecting a cell reveals the median and 10th-to-90th-percentile range. The same boundaries and colour scale are used for all recorded ESMODE filters. Cells with fewer than 20 observations are not displayed.

Across the full dataset, the pooled correlation between load and energy is 0.643. After subtracting station-specific means from both measurements, it rises to 0.769. Transmission power has a pooled correlation of 0.451 with energy, but there is no within-station variation in that measurement in this file. A within-station correlation is therefore undefined.

These are descriptive associations. The exact ESMODE encoding is unknown, so the filters distinguish zero from non-zero recorded values without assuming they are treatment groups or verified energy-saving states. Neither the matrix nor the correlations identify causal savings.

## Reproduce the experiments

The [pinned source file](https://github.com/TechLeoo/Predictive-Modeling-for-5G-Energy-Consumption/blob/e500e6e94640f9ac4e3ca0e3fd8232aa6cc97250/5G_energy_consumption_dataset.csv) is checked against Git blob `c7db4696092a3adcdbd8a61a25599de10f0b0b1c` and the expected row count. The source's measurement units, collection protocol and upstream redistribution licence have not been established. The raw file is not distributed here. If you have permission to use it, save the exact bytes as `5G_energy_consumption_dataset.csv`.

With Python 3.11:

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python operations_report.py --data 5G_energy_consumption_dataset.csv
```

Open `results/operations/index.html` to inspect the regenerated results. The command also creates `summary.json` and an aggregate JavaScript data payload. The [recorded data payload](operations/report-data.js) includes the source fingerprint, software versions, temporal cutoffs, evaluation populations and model metrics. It does not include individual station identifiers or prediction records.

The [same-hour and one-hour modelling benchmarks](docs/model-benchmarks.md) describe the separate Random Forest, XGBoost and LightGBM experiments in `run.py`. Those experiments use a different temporal design and should not be treated as a direct comparison with the embargoed forecasting results above.

The report workflow runs the Python tests and builds the interactive report from the pinned data. Chromium tests exercise horizon, model and cohort changes, hourly navigation, station splits, the operating matrix, export and mobile detail panels. The modelling workflow runs the full benchmark when its core implementation changes or when invoked manually.

## Limitations

The observation window covers only one week. The source does not establish whether the data are simulated or collected from a live network, nor the physical units of the energy and power columns. All errors are expressed in source units. The report is a retrospective analysis, not a live monitoring system, and it does not predict or quantify causal energy savings.
