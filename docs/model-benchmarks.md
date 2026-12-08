# Same-hour estimation and one-hour forecast benchmarks

The dataset used in this project records energy consumption, network load, transmission power and energy-saving modes at 5G base stations. I compare models for estimating energy consumption from observed operating measurements, predicting it one hour in advance and estimating it at stations excluded from model training.

## What the data represents

The source file is [5G_energy_consumption_dataset.csv](https://github.com/TechLeoo/Predictive-Modeling-for-5G-Energy-Consumption/blob/e500e6e94640f9ac4e3ca0e3fd8232aa6cc97250/5G_energy_consumption_dataset.csv), pinned to commit `e500e6e94640f9ac4e3ca0e3fd8232aa6cc97250`. The Git blob identifier is `c7db4696092a3adcdbd8a61a25599de10f0b0b1c`. The expected source contains 92,629 rows. The loader checks both the row count and the exact file bytes before a full experiment. The file is not redistributed here because its original upstream licence and measurement documentation have not been established.

| Column | Role |
|---|---|
| `Time` | Observation timestamp, parsed as year, month, day, hour, minute and second. |
| `BS` | Base-station identifier, treated as a category rather than a numerical scale. |
| `Energy` | The numerical target to estimate. Its physical unit is not independently verified. |
| `load` | Recorded load measurement. |
| `ESMODE` | Recorded energy-saving mode value. The precise encoding is not documented. |
| `TXpower` | Recorded transmission-power measurement. The physical unit is not verified. |

For example, the first source observation is station `B_0` at 01:00 on 1 January 2023, with `Energy` equal to 64.27503737, `load` equal to 0.48793617, `ESMODE` equal to 0 and `TXpower` equal to 7.1017189835. That is a concrete example of the inputs and target, not evidence that any one feature causes a change in consumption. The source does not establish whether the observations are simulated or measured in a live network.

## How the experiment works

First, `data.py` verifies the source, checks the schema, removes exact duplicate rows and parses timestamps. Invalid targets, missing station identifiers and invalid timestamps fail explicitly. Missing numeric inputs are handled inside each model pipeline, so the replacement values are learned only from the training data. Hour, day of the week and month are derived from the timestamp to give models some context about recurring patterns.

The experiment uses the first 60% of distinct timestamps for training, the next 20% for model selection and the final 20% for testing. Models are selected by validation RMSE before they are refitted on the combined training and validation periods. The last fifth is kept separate until the final comparison. Every observation from the same timestamp stays on the same side of the split, even when it comes from a different station. This is a more meaningful test of performance on later observations than a random row split, which could put near-identical adjacent observations on both sides. All available rows are considered before deduplication; the resulting training and test row counts are recorded in the audit.

Station names are converted into indicator columns using one-hot encoding. For instance, the model receives a numerical indicator for station `B_0` instead of treating its name as an ordered number. An unseen station receives zeros for the learned station indicators. That allows prediction without a crash, but performance on unfamiliar stations may still be poor. The audit records any unseen station identifiers.

## Models and evaluation

A median baseline predicts the same training-set median for every observation. It is a useful reference because a complex model should improve on a simple rule. Random Forest averages many decision trees, which can capture nonlinear relationships without relying on one tree alone. XGBoost and LightGBM build trees in sequence, with later trees correcting the errors of earlier ones. The models use fixed settings and the same validation period. A historical station mean provides a stronger baseline than a global median, since different stations may have very different energy requirements. The default 100 trees are a starting configuration, not an assertion of optimality.

Mean absolute error (MAE) measures the average size of prediction errors. Root mean squared error (RMSE) gives more weight to larger errors. Both are expressed in the source target's units. R² describes improvement in squared error relative to predicting the test-set mean and can be negative when predictions are poor. None of these measures by itself proves that a model is suitable for network deployment.

`run.py` prints each model's metrics and writes a comparison chart, an hourly comparison of observed and estimated mean energy, a prediction CSV and an audit file containing the split dates, dataset identifier and software versions. The hourly chart is useful for seeing whether a model follows changes over time, although averaging across stations can hide individual errors.

## Run the experiment

Use Python 3.10 or later with an isolated environment. From the repository root:

```bash
python -m venv .venv
# Activate on Linux/macOS: source .venv/bin/activate
# Activate on Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest -q
```

If you have permission to use the original data, download the exact raw file from the pinned source above and save it as `5G_energy_consumption_dataset.csv`. Do not open and resave it in a spreadsheet editor because that may change the file hash. Then run:

```bash
python run.py --data 5G_energy_consumption_dataset.csv --output results/full
```

The default execution uses two worker threads and compares the three tree models, the median baseline and a historical station mean. It also runs one-hour-ahead forecasting and a station-held-out experiment. The `--jobs` and `--trees` flags let you adjust computational cost. The experiment deliberately rejects substitute or modified CSVs through the command-line interface. The test suite uses separately generated fixtures through the Python API, which is useful for checking behaviour without distributing the original data.

## Results and limitations

The [full-data workflow](https://github.com/LeonardLeo/5G-Base-Station-Energy-Estimation-and-Forecasting/actions/runs/47684881541) ran all three experiments using the original 92,629-row CSV.

### Estimating energy from operating measurements

The model selection criterion was validation RMSE. Random Forest achieved the lowest validation RMSE, at 2.856, and was selected before evaluating the final period.

| Model | Validation MAE | Validation RMSE | Validation R² |
| --- | ---: | ---: | ---: |
| Historical station mean | 3.432 | 5.132 | 0.8581 |
| Median baseline | 10.369 | 14.234 | -0.0916 |
| Random Forest | 1.859 | 2.856 | 0.9561 |
| XGBoost | 3.057 | 4.021 | 0.9129 |
| LightGBM | 2.329 | 3.099 | 0.9483 |

On the final chronological holdout, the models produced the following results.

| Model | MAE | RMSE | R² |
| --- | ---: | ---: | ---: |
| Historical station mean | 3.433 | 4.986 | 0.8749 |
| Median baseline | 10.892 | 15.178 | -0.1589 |
| Random Forest | 1.739 | 2.629 | 0.9652 |
| XGBoost | 3.131 | 4.063 | 0.9170 |
| LightGBM | 2.433 | 3.225 | 0.9477 |

The selected Random Forest model had the lowest error of the three tree models. In the linked run, fitting and predicting took about 212 seconds for Random Forest and 1.2 seconds for LightGBM. LightGBM trades some accuracy on the chronological holdout for much shorter execution time on that runner. Timings depend on the configuration and hardware.

### Forecasting one hour ahead

Estimating energy using operating measurements taken at the same time is different from forecasting energy using information available beforehand. To test the latter, I joined each station observation to its reading exactly one hour earlier. Gaps are not treated as consecutive hours. The experiment retained 66,120 eligible observations, including 4,565 in the test period.

The persistence baseline simply repeats the previous energy reading. The linear model uses previous energy, load, energy-saving mode and transmission power, together with the known target hour.

| Model | Validation RMSE | Test MAE | Test RMSE | Test R² |
| --- | ---: | ---: | ---: | ---: |
| Persistence | 2.846 | 1.601 | 2.448 | 0.9713 |
| Linear regression | 2.682 | 1.743 | 2.459 | 0.9711 |

Linear regression was selected on validation RMSE. On the held-out period it did not improve on persistence: the previous reading alone gave slightly lower MAE and RMSE. A more complex forecast is therefore not automatically preferable for this dataset.

### Estimating consumption at unfamiliar stations

The third experiment holds out all records from 185 stations, leaving 738 stations for training. It tests transfer to different stations, not forecasting at a later time. The station-mean baseline falls back to the global training mean for unfamiliar identifiers.

| Model | MAE | RMSE | R² |
| --- | ---: | ---: | ---: |
| Historical station mean | 11.570 | 14.720 | -0.0051 |
| Median baseline | 11.241 | 15.483 | -0.1120 |
| Random Forest | 3.655 | 5.298 | 0.8698 |
| XGBoost | 3.814 | 5.379 | 0.8658 |
| LightGBM | 3.716 | 5.295 | 0.8699 |

All three tree models improve on the simple baselines at unfamiliar stations. However, their errors are larger than those in the chronological holdout. LightGBM and Random Forest have nearly identical RMSE in this experiment. One group split is not enough to establish that either model will consistently outperform the other.

### Limitations

The source does not establish the energy measurement unit or how the observations were collected. The results are descriptive predictive experiments, not evidence of causal energy savings. The forecasting experiment assumes that the preceding hourly measurements are available when each prediction is made. Additional time windows and station-held-out splits would be needed before considering deployment.

## Implementation files

- `data.py`: source verification, validation, feature preparation and chronological split.
- `models.py`: preprocessing, estimator definitions and scoring.
- `run.py`: command-line experiment, audit records and figures.
- `tests/test_pipeline.py`: source guard, temporal isolation and complete fixture execution.
- `requirements.txt`: runtime and test dependencies.

The GitHub Actions workflow runs the tests and the complete experiment on the pinned source when authorised. Its artifacts contain aggregate metrics and charts rather than the original dataset or individual prediction records.
