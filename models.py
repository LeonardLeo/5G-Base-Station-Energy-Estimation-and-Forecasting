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
