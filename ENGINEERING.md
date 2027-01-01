# Engineering and reproduction guide

## Architecture

CSV → duplicate / group separation → preprocessing → regression → dashboard.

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

## Release gates

- The workflow runs actual tests and builds the container; check Actions for run status. A checked-in workflow does not establish a passing result.
- Review dependencies and scan for secrets before publishing.
- Keep private until the repository owner approves public visibility.
- This AI-assisted demo is not a production deployment or evidence of independent candidate implementation.
