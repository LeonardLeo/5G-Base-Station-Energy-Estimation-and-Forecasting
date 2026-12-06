# Estimating energy consumption at 5G base stations

A mobile network has to serve changing traffic throughout the day, even when demand is low. A base station's energy consumption is likely to vary with that traffic, the power settings and the energy-saving mode in use. Estimating consumption from these measurements could help an engineer understand expected demand and investigate unusual operating conditions. This project compares several regression models for that task. Regression means predicting a numerical quantity rather than assigning an observation to a category.

The starting point is the [original Python project](https://github.com/TechLeoo/Predictive-Modeling-for-5G-Energy-Consumption/tree/e500e6e94640f9ac4e3ca0e3fd8232aa6cc97250). Its scripts converted timestamps into date features, encoded base-station identifiers, randomly divided the observations and trained an XGBoost model. The redevelopment retains the original prediction problem but makes the evaluation reproducible and separates the stages of the experiment. The original evaluation script also imported predictions from a module that did not define them. The new entry point explicitly fits and evaluates each model.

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

Use Python 3.10 or later with an isolated environment. From the extracted project directory:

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

The default execution uses two worker threads and compares the three tree models, the median baseline and a historical station mean. It also runs a separate one-hour-ahead forecasting experiment. The `--jobs` and `--trees` flags let you adjust computational cost. The experiment deliberately rejects substitute or modified CSVs through the command-line interface. The test suite uses separately generated fixtures through the Python API, which is useful for checking behaviour without distributing the original data.

## Results and limitations

The full experiment has now been run in Python using the original 92,629-row CSV, retrieved from its pinned source and verified by the loader. All three automated tests also passed. The [execution logs and results archive](https://github.com/LeonardLeo/5G_Energy_Modelling/actions/runs/47638629216) contain the actual model scores and generated charts.

| Model | MAE | RMSE | R² |
| --- | ---: | ---: | ---: |
| Median baseline | 10.892 | 15.178 | -0.1589 |
| Random Forest | 1.739 | 2.629 | 0.9652 |
| XGBoost | 3.131 | 4.063 | 0.9170 |
| LightGBM | 2.433 | 3.225 | 0.9477 |

Random Forest gave the lowest error on the chronological holdout. Its average absolute error was around 1.74 on the original energy scale, compared with 10.89 for a model that simply predicts the training median. This suggests that the operational measurements and station identifiers contain information useful for estimating energy consumption.

The comparison also shows a practical trade-off. Random Forest took about 182 seconds to fit and predict on the hosted CPU runner, whereas LightGBM took about one second. LightGBM had a larger error but may be worth considering when computational time matters. These timings are specific to the tested configurations and environment.

These scores are from the initial fixed-model comparison. The revised experiment adds a validation period and selects the model before reporting test results. The expanded results will be recorded from the corresponding workflow run. Neither experiment establishes performance at entirely unfamiliar stations.

A chronological holdout evaluates estimates of later energy values given observed contemporaneous load, mode and transmission power. It is not a forecast of future energy from information available in advance. To make such a forecast, future operating inputs would have to be known, planned or forecast separately. The separate forecasting experiment matches each observation to the same station exactly one hour earlier. It compares the persistence baseline, which predicts that the previous reading will repeat, with linear regression using earlier energy, load, mode and power values and the known target hour. Missing hours are excluded rather than bridged. This is a rolling one-hour-ahead experiment, assuming those prior readings are available. Additional validation across multiple time windows and unfamiliar stations, and a review of source measurement definitions would be needed for a deployment decision. The experiment identifies predictive associations rather than causal energy savings.

## Repository layout

- `data.py`: source verification, validation, feature preparation and chronological split.
- `models.py`: preprocessing, estimator definitions and scoring.
- `run.py`: command-line experiment, audit records and figures.
- `tests/test_pipeline.py`: source guard, temporal isolation and complete fixture execution.
- `results/fixture_test_log.txt`: actual local test output.
- `results/verification.md`: engineering checkpoints and remaining verification.
- `requirements.txt`: runtime and test dependencies.

The included GitHub Actions workflow runs the tests and attempts the full experiment using the pinned source after upload. It uploads aggregate results and execution logs rather than the raw CSV or row-level predictions. Run it only if access and use of the original data are authorised. The workflow has passed on GitHub using the original source. The archived results contain aggregate metrics and charts, not the original dataset.
