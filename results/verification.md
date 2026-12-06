# Verification checkpoint

Source commit: e500e6e94640f9ac4e3ca0e3fd8232aa6cc97250
CSV Git blob: c7db4696092a3adcdbd8a61a25599de10f0b0b1c
Expected rows: 92,629 (not independently counted in the Python runtime).

## Engineering changes

1. Audited the original source scripts and pinned the dataset identity. Corrected the original evaluation-module import error by consolidating orchestration.
2. Added exact blob checking, schema and timestamp checks, duplicate accounting, numeric validation and calendar features.
3. Replaced random row splitting with a chronological timestamp holdout and training-only preprocessing, including unseen-station handling.
4. Added median, Random Forest, XGBoost and LightGBM comparisons with MAE, RMSE and R², a reproducible seed, audit JSON and two generated charts.
5. Added tests, dependency specification, CLI, documentation and packaging. Executed all four models on a small synthetic fixture: three tests passed, one LightGBM feature-name warning. No full-data execution completed.

These are five implementation stages, not five independently reviewed completed production releases. Full-data results, data provenance beyond the original repository, physical measurement units, and GitHub execution remain outstanding. Source CSV is not included; original repository unchanged. The Python runtime's direct GitHub DNS lookup failed. Do not present fixture metrics as original-data findings.

## README checks

- Source fidelity: checked the source schema, sample, original scripts and blob identifier against the GitHub connection.
- Beginner comprehension: explains regression, one-hot encoding, chronological holdout and metrics.
- Explanatory depth: describes choices, trade-offs and what a later-period estimate means.
- Voice: British English, plain prose and concrete source example.
- Runnable instructions: test suite executed; full command and source links documented. GitHub rendering and full-data command remain unverified.
