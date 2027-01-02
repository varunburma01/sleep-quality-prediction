# Sleep Quality Prediction & Analytics Dashboard

An exploratory regression dashboard that compares sleep-quality predictions against a simple baseline. The source CSV is deliberately excluded because its redistribution rights are unverified. This is not a clinical model and has not been validated on patients.

## Run
Python 3.12. `python -m pip install -r requirements.txt`. After verifying the source and license, place the CSV at `data/sleep.csv`; the current script can also download the CSV from its documented source if absent. Run `python train_model.py`; then `python -m streamlit run app.py`. Source URL and hash are in `current_metrics.json`. No raw records or serialized model included. The earlier `legacy/sleep_model.py` is a distinct synthetic reconstruction.

## Experiment
374 source records, 109 unique modeling rows after duplicate removal, 87 train and 22 holdout, group split with zero feature-group overlap. Person ID and disorder labels excluded. Training-only encoders and scaler, median baseline, linear regression and random forest. See `current_metrics.json` and `current_evaluation.txt` for current reproducible measurements, and `recorded_metrics.json` for the December 2026 run. One small holdout and possible dataset bias constrain generalization; metrics are exploratory, not clinical evidence.

## Testing
The regression checks validate group separation and reproducibility. A January 2027 CI run passed generated-fixture tests and the container build. The dashboard has not been independently smoke-tested with the external CSV.

## Engineering guide
See [engineering and reproduction guide](ENGINEERING.md) for CI, container usage, and release gates.

## Development note
The regression pipeline and initial evaluation were developed with AI assistance. Reproducing the experiment on a verified local copy of the dataset is part of the personal review.

### January 2027 data validation update
Seven local fixture tests passed; the external CSV and dashboard were not rerun in this environment.

Personal reproduction and extension tasks: [contribution record](https://github.com/varunburma01/portfolio-project-roadmap/blob/main/CONTRIBUTIONS.md#sleep-regression).
