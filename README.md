# Sleep Quality Prediction & Analytics Dashboard

Exploratory ML regression demonstration, AI-assisted. Restored earlier source and re-executed using the previously obtained public CSV, which is NOT included because its redistribution rights have not been verified. Not a clinical model, not validated on patients, and candidate personal ownership is pending.

## Run
Python 3.12. `python -m pip install -r requirements.txt`. After verifying the source and license, place the CSV at `data/sleep.csv`; the current script can also download the CSV from its documented source if absent. Run `python train_model.py`; then `python -m streamlit run app.py`. Source URL and hash are in `current_metrics.json`. No raw records or serialized model included. The earlier `sleep_model.py` is a distinct synthetic reconstruction.

## Experiment
374 source records, 109 unique modeling rows after duplicate removal, 87 train and 22 holdout, group split with zero feature-group overlap. Person ID and disorder labels excluded. Training-only encoders and scaler, median baseline, linear regression and random forest. See `current_metrics.json` and `current_evaluation.txt` for current reproducible measurements, and `recorded_metrics.json` for the December 2026 run. One small holdout and possible dataset bias constrain generalization; metrics are exploratory, not clinical evidence.

## Testing
Fresh regression execution validates group separation and writes metrics; the dashboard has not been re-run in the present environment. Do not present as independently implemented until you reproduce the code and document your own modifications.

## Engineering guide
See [engineering and reproduction guide](ENGINEERING.md) for CI, container usage, and release gates.
