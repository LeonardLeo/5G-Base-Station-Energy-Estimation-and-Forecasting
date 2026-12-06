import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
import pytest
from data import load_data, split_data, split_three, lagged_data, git_blob_sha
from models import station_mean, forecast_experiment, unseen_station_experiment
from run import run


@pytest.fixture
def sample(tmp_path):
    rows = []
    for i, t in enumerate(pd.date_range('2023-01-01', periods=20, freq='h')):
        for station in ['B_0', 'B_1' if i < 16 else 'B_new']:
            rows.append([t.strftime('%Y%m%d %H%M%S'), station, 10+i*2, i/20, 0, 7])
    rows.append(rows[0])
    path = tmp_path/'fixture.csv'
    pd.DataFrame(rows, columns=['Time','BS','Energy','load','ESMODE','TXpower']).to_csv(path,index=False)
    return path


def test_provenance_guard(sample):
    assert len(git_blob_sha(sample)) == 40
    with pytest.raises(ValueError, match='Unexpected source blob'):
        load_data(sample)


def test_time_split(sample):
    df, audit = load_data(sample, verify_source=False)
    train, test, cutoff = split_data(df)
    assert audit['duplicate_rows'] == 1
    assert len(train)+len(test) == 40
    assert train.Time.max() < cutoff <= test.Time.min()
    assert set(train.Time).isdisjoint(test.Time)


def test_complete_fixture_pipeline(sample, tmp_path):
    audit, metrics = run(sample, tmp_path/'output', verify_source=False, trees=3, jobs=1)
    assert not audit['source_verified']
    assert audit['unseen_stations'] == ['B_new']
    assert set(metrics.model) == {'median_baseline','random_forest','xgboost','lightgbm','station_mean'}
    assert metrics[['mae','rmse']].notna().all().all()
    for name in ['metrics.csv','predictions.csv','audit.json','model_errors.png','hourly_predictions.png','validation.csv','forecast.json','unseen_stations.json']:
        assert (tmp_path/'output'/name).is_file()


def test_three_periods(sample):
    df, _ = load_data(sample, verify_source=False)
    train, validation, test = split_three(df)
    assert len(train)+len(validation)+len(test)==len(df)
    assert train.Time.max()<validation.Time.min()
    assert validation.Time.max()<test.Time.min()


def test_exact_lag_does_not_bridge_missing_hours(sample):
    df, _ = load_data(sample, verify_source=False)
    station = df.loc[df.BS=="B_0"].copy()
    gap = station.Time.iloc[3]
    station = station.loc[station.Time != gap]
    lag = lagged_data(station)
    assert gap + pd.Timedelta(hours=1) not in set(lag.Time)
    assert (lag.Energy-lag.previous_Energy==2).all()


def test_station_fallback_uses_only_training(sample):
    df, _ = load_data(sample, verify_source=False)
    train, validation, test = split_three(df)
    unknown = test.loc[test.BS=="B_new"]
    assert (station_mean(train,unknown)==train.Energy.mean()).all()


def test_forecast_uses_lags_not_current_inputs(sample):
    df, _ = load_data(sample, verify_source=False)
    train, validation, test = split_three(df)
    report = forecast_experiment(df, validation.Time.min(), test.Time.min())
    assert "Energy" not in report["features"]
    assert "load" not in report["features"]
    assert "previous_Energy" in report["features"]
    assert report["test"]["linear"]["rmse"] < 1e-8


def test_unseen_station_experiment(sample):
    df, _ = load_data(sample, verify_source=False)
    result = unseen_station_experiment(df, trees=2, jobs=1)
    assert result['train_rows'] + result['test_rows'] == len(df)
    assert result['train_stations'] + result['test_stations'] == df.BS.nunique()
    assert set(result['metrics']) == {'station_mean','median_baseline','random_forest','xgboost','lightgbm'}
