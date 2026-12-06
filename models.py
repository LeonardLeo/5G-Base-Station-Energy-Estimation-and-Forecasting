"""Fit preprocessing on training observations only and compare regressors."""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from data import FEATURES


def make_models(seed=42, trees=100, jobs=2):
    return {
        'median_baseline': DummyRegressor(strategy='median'),
        'random_forest': RandomForestRegressor(n_estimators=trees, min_samples_leaf=2, random_state=seed, n_jobs=jobs),
        'xgboost': XGBRegressor(n_estimators=trees, max_depth=6, learning_rate=.1, objective='reg:squarederror', random_state=seed, n_jobs=jobs),
        'lightgbm': LGBMRegressor(n_estimators=trees, learning_rate=.1, random_state=seed, n_jobs=jobs, verbosity=-1),
    }


def make_pipeline(estimator):
    pre = ColumnTransformer([
        ('station', OneHotEncoder(handle_unknown='ignore', sparse_output=False), ['BS']),
        ('numeric', SimpleImputer(strategy='median', keep_empty_features=True), [c for c in FEATURES if c != 'BS']),
    ])
    return Pipeline([('preprocess', pre), ('model', estimator)])


def evaluate(y, predictions):
    return {'mae': float(mean_absolute_error(y, predictions)),
            'rmse': float(np.sqrt(mean_squared_error(y, predictions))),
            'r2': float(r2_score(y, predictions)) if len(y) > 1 and np.ptp(y) else None}


def station_mean(train, test):
    """Predict using training-only station history, with a global fallback."""
    averages = train.groupby("BS").Energy.mean()
    return test.BS.map(averages).fillna(train.Energy.mean()).to_numpy(dtype=float)


def forecast_experiment(df, validation_start, test_start):
    """One-hour-ahead forecast with previous-hour observations only."""
    from data import lagged_data
    from sklearn.linear_model import LinearRegression
    from sklearn.pipeline import make_pipeline as numeric_pipeline
    lag = lagged_data(df)
    features = ["previous_Energy", "previous_load", "previous_ESMODE",
                "previous_TXpower", "hour"]
    train = lag.loc[lag.Time < validation_start]
    validation = lag.loc[(lag.Time >= validation_start) & (lag.Time < test_start)]
    test = lag.loc[lag.Time >= test_start]
    if min(len(train), len(validation), len(test)) == 0:
        raise ValueError("Insufficient consecutive observations in one or more periods")
    model = numeric_pipeline(SimpleImputer(strategy="median"), LinearRegression())
    model.fit(train[features], train.Energy)
    scores = {"persistence": evaluate(validation.Energy, validation.previous_Energy),
              "linear": evaluate(validation.Energy, model.predict(validation[features]))}
    selected = min(scores, key=lambda name: scores[name]["rmse"])
    development = lag.loc[lag.Time < test_start]
    model.fit(development[features], development.Energy)
    return {"eligible_rows": len(lag), "train_rows": len(train), "validation_rows":len(validation),
            "test_rows":len(test), "features":features, "selected_model":selected,
            "validation":scores,
            "test":{"persistence":evaluate(test.Energy,test.previous_Energy),
                    "linear":evaluate(test.Energy,model.predict(test[features]))}}

def unseen_station_experiment(df, trees=100, jobs=2):
    """Hold out entire stations; this measures spatial transfer, not forecasting."""
    from sklearn.model_selection import GroupShuffleSplit
    splitter = GroupShuffleSplit(n_splits=1, test_size=.2, random_state=42)
    train_idx, test_idx = next(splitter.split(df, groups=df.BS))
    train, test = df.iloc[train_idx], df.iloc[test_idx]
    assert not set(train.BS).intersection(test.BS)
    scores = {"station_mean": evaluate(test.Energy, station_mean(train, test))}
    for name, estimator in make_models(trees=trees, jobs=jobs).items():
        model = make_pipeline(estimator)
        model.fit(train[FEATURES], train.Energy)
        scores[name] = evaluate(test.Energy, model.predict(test[FEATURES]))
    return {"train_rows": len(train), "test_rows": len(test),
            "train_stations": int(train.BS.nunique()),
            "test_stations": int(test.BS.nunique()), "seed": 42,
            "metrics": scores}
