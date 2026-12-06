import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
import pytest
from data import load_data, split_data, git_blob_sha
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
    assert set(metrics.model) == {'median_baseline','random_forest','xgboost','lightgbm'}
    assert metrics[['mae','rmse']].notna().all().all()
    for name in ['metrics.csv','predictions.csv','audit.json','model_errors.png','hourly_predictions.png']:
        assert (tmp_path/'output'/name).is_file()
