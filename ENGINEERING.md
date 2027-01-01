# Grouped regression and input quality

## Design

train_model.py removes duplicate modeling rows, validates required fields and numeric values, and uses grouped holdout to prevent identical-feature leakage. A median regressor is the baseline; encoders/scalers are trained inside each pipeline. The dashboard uses a predefined linear model rather than selecting on test-set MAE.

## Reproduce

Use Python 3.12. All examples use educational data; no credentials or real personal data are required.

```sh
python -m pip install -r requirements.txt
python -m unittest -v test_regression
python -m py_compile app.py train_model.py
```

## Container demo

```sh
docker build -t portfolio-demo .
docker run --rm -p 127.0.0.1:8501:8501 portfolio-demo
```
The dashboard requires a locally trained `results/linear_model.joblib`. First train using a legally obtained dataset per README, then mount its results directory read-only at `/app/results`. CI only tests generated fixtures, not the external dataset.
Open http://localhost:8501. Bind only to localhost for review; not a public service.

## Evidence and boundaries

Seven local fixture checks cover split reproducibility, duplicate removal, missing columns, invalid numeric/category input and numeric strings. The real CSV metrics remain historical; the dataset license is unverified and no raw data is committed.

## Next validation

Obtain a verified licensed source, use grouped cross-validation within training, and independently smoke-test the dashboard.

See [CI runs](https://github.com/varunburma01/sleep-quality-prediction/actions) for commit-specific test and container status.
