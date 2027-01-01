"""Reproduce a small sleep-quality regression experiment (educational only)."""
from pathlib import Path
import hashlib, json, urllib.request
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import joblib

ROOT = Path(__file__).resolve().parent
SOURCE = 'https://raw.githubusercontent.com/broskunta/Sleep-Health-and-Lifestyle-Dataset/main/Sleep_health_and_lifestyle_dataset.csv'
DATA = ROOT / 'data/sleep.csv'
TARGET = 'Quality of Sleep'
NUM = ['Age','Sleep Duration','Physical Activity Level','Stress Level','Heart Rate','Daily Steps']
CAT = ['Gender','Occupation']
FEATURES = NUM + CAT

def get_data():
    if not DATA.exists():
        DATA.parent.mkdir(exist_ok=True)
        with urllib.request.urlopen(SOURCE,timeout=30) as response:
            DATA.write_bytes(response.read())
    return pd.read_csv(DATA,keep_default_na=False)

def prepare(df):
    # No person ID, sleep-disorder label or blood pressure in the model.
    missing = set(FEATURES + [TARGET]) - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    clean = df.drop_duplicates(subset=FEATURES+[TARGET]).copy()
    for col in NUM + [TARGET]:
        clean[col] = pd.to_numeric(clean[col], errors="raise")
    if not np.isfinite(clean[NUM + [TARGET]].to_numpy(dtype=float)).all():
        raise ValueError("Nonfinite numeric value")
    if clean[CAT].isna().any().any() or any(clean[c].astype(str).str.strip().eq("").any() for c in CAT):
        raise ValueError("Missing category value")
    groups = pd.util.hash_pandas_object(clean[FEATURES], index=False).astype(str)
    split = GroupShuffleSplit(n_splits=1,test_size=.2,random_state=42)
    tr,te=next(split.split(clean,groups=groups))
    assert not set(groups.iloc[tr]).intersection(groups.iloc[te])
    return clean,groups,tr,te

def run():
    raw=get_data(); clean,groups,tr,te=prepare(raw)
    X,y=clean[FEATURES],clean[TARGET]
    Xtr,Xte,ytr,yte=X.iloc[tr],X.iloc[te],y.iloc[tr],y.iloc[te]
    scores={}; predictions=pd.DataFrame({'observed':yte.reset_index(drop=True)})
    models={'median_baseline':DummyRegressor(strategy='median'),'linear_regression':LinearRegression(),'random_forest':RandomForestRegressor(n_estimators=100,min_samples_leaf=2,random_state=42,n_jobs=1)}
    fitted={}
    for name,est in models.items():
        pre=ColumnTransformer([('num',StandardScaler(),NUM),('cat',OneHotEncoder(handle_unknown='ignore'),CAT)])
        model=Pipeline([('prep',pre),('model',est)])
        model.fit(Xtr,ytr); pred=model.predict(Xte); fitted[name]=model
        scores[name]={'MAE':float(mean_absolute_error(yte,pred)),'RMSE':float(np.sqrt(mean_squared_error(yte,pred))),'R2':float(r2_score(yte,pred))}
        predictions[name]=pred
    best=min(('linear_regression','random_forest'),key=lambda k:scores[k]['MAE'])
    baseline=scores['median_baseline']['MAE']
    results={'source':SOURCE,'sha256':hashlib.sha256(DATA.read_bytes()).hexdigest(),'raw_rows':len(raw),'raw_columns':len(raw.columns),'exact_duplicates_excluding_id':int(raw.drop(columns='Person ID').duplicated().sum()),'unique_model_rows':len(clean),'feature_count':len(FEATURES),'train_rows':len(tr),'test_rows':len(te),'train_feature_groups':groups.iloc[tr].nunique(),'test_feature_groups':groups.iloc[te].nunique(),'group_overlap':0,'seed':42,'metrics':scores,'lowest_test_mae_model':best,'MAE_reduction_vs_median_pct':100*(baseline-scores[best]['MAE'])/baseline if baseline else None,'sklearn':sklearn.__version__,'note':'One holdout of a small public dataset. Model comparison is exploratory, not an externally validated performance estimate or causal/medical claim.'}
    out=ROOT/'results'; out.mkdir(exist_ok=True)
    (out/'metrics.json').write_text(json.dumps(results,indent=2)+'\n')
    predictions.to_csv(out/'holdout_predictions.csv',index=False)
    # Dashboard defaults to linear regression (chosen a priori, not from test-set selection).
    joblib.dump(fitted['linear_regression'],out/'linear_model.joblib')
    print(json.dumps(results,indent=2)); return results

if __name__=='__main__': run()
