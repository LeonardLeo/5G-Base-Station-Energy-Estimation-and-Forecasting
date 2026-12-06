"""Run the complete experiment and write metrics, predictions and plots."""
import argparse
import json
from pathlib import Path
from time import perf_counter
from importlib.metadata import version
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from data import load_data, split_data, FEATURES
from models import make_models, make_pipeline, evaluate


def run(path, output, *, verify_source=True, trees=100, jobs=2):
    df, audit = load_data(path, verify_source)
    train, test, cutoff = split_data(df)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    results = []
    predictions = test[['Time','BS','Energy']].copy()
    for name, estimator in make_models(trees=trees, jobs=jobs).items():
        model = make_pipeline(estimator)
        start = perf_counter()
        model.fit(train[FEATURES], train.Energy)
        pred = model.predict(test[FEATURES])
        row = {'model': name, **evaluate(test.Energy.to_numpy(), pred), 'seconds': round(perf_counter()-start, 3)}
        print(json.dumps(row), flush=True)
        predictions[name] = pred
        results.append(row)
    metrics = pd.DataFrame(results)
    metrics.to_csv(output/'metrics.csv', index=False)
    predictions.to_csv(output/'predictions.csv', index=False)
    audit.update({'train_rows': len(train), 'test_rows': len(test), 'cutoff': str(cutoff),
                  'train_end': str(train.Time.max()), 'test_end': str(test.Time.max()),
                  'unseen_stations': sorted(set(test.BS)-set(train.BS)), 'trees': trees, 'seed': 42,
                  'versions': {m: version(m) for m in ['pandas','scikit-learn','xgboost','lightgbm','matplotlib']}})
    (output/'audit.json').write_text(json.dumps(audit, indent=2)+'\n')
    label = 'Original source' if audit['source_verified'] else 'Unverified input / fixture'
    ax = metrics.set_index('model')[['mae','rmse']].plot.bar(figsize=(9,5), rot=15, title=f'{label}: chronological holdout errors')
    ax.set_ylabel('Energy (source units)')
    ax.figure.tight_layout()
    ax.figure.savefig(output/'model_errors.png', dpi=160)
    plt.close(ax.figure)
    # Hourly means show time alignment without claiming causal effects.
    cols = ['Energy'] + list(metrics.model)
    hourly = predictions.set_index('Time')[cols].resample('h').mean()
    ax = hourly.plot(figsize=(11,5), title=f'{label}: observed and estimated hourly mean energy')
    ax.set_ylabel('Energy (source units)')
    ax.figure.tight_layout()
    ax.figure.savefig(output/'hourly_predictions.png', dpi=160)
    plt.close(ax.figure)
    return audit, metrics


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True)
    parser.add_argument('--output', default='results/full')
    parser.add_argument('--trees', type=int, default=100)
    parser.add_argument('--jobs', type=int, default=2)
    args = parser.parse_args()
    run(args.data, args.output, trees=args.trees, jobs=args.jobs)
