"""AI-assisted reconstruction of a sleep-score regression prototype.
Synthetic simulation only; not a clinical model or the original benchmark.
Install: pip install numpy scikit-learn
Run: python sleep_model.py
"""
import json
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, r2_score

def evaluate(seed=42):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(374, 12))
    y = 7 + .8*x[:,0] - .55*x[:,1] + .5*x[:,2] + rng.normal(0,.6,374)
    a,b,c,d = train_test_split(x,y,test_size=22,random_state=seed)
    results = {"samples":len(x),"holdout":len(d)}
    for name,model in [("median",DummyRegressor(strategy="median")),("random_forest",RandomForestRegressor(n_estimators=100,random_state=seed))]:
        pred = model.fit(a,c).predict(b)
        results[name] = {"mae":float(mean_absolute_error(d,pred)),"r2":float(r2_score(d,pred))}
    return results

if __name__ == "__main__":
    print(json.dumps(evaluate(),indent=2))
