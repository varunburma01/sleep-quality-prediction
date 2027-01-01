"""Run: streamlit run app.py. This educational model is not a medical tool."""
from pathlib import Path
import json
import pandas as pd
import joblib
import streamlit as st
from train_model import get_data, FEATURES, NUM, CAT, run, ROOT

st.set_page_config(page_title='Sleep Quality Explorer',layout='wide')
st.title('Sleep Quality Explorer')
st.caption('Educational regression prototype · public lifestyle dataset · not a diagnosis or clinical prediction')
if not (ROOT/'results/linear_model.joblib').exists(): run()
df=get_data(); metrics=json.loads((ROOT/'results/metrics.json').read_text())
a,b,c=st.columns(3)
a.metric('Raw records',metrics['raw_rows']); b.metric('Unique modeling rows',metrics['unique_model_rows']); c.metric('Holdout rows',metrics['test_rows'])
st.subheader('Explore the dataset')
col=st.selectbox('Compare sleep quality with',NUM,index=1)
st.scatter_chart(df,x=col,y='Quality of Sleep')
st.subheader('Held-out model comparison')
st.dataframe(pd.DataFrame(metrics['metrics']).T, width='stretch')
st.caption(metrics['note'])
st.subheader('Try an illustrative prediction')
inputs={}
for name in NUM:
    lo,hi=float(df[name].min()),float(df[name].max())
    inputs[name]=st.slider(name,lo,hi,float(df[name].median()))
for name in CAT: inputs[name]=st.selectbox(name,sorted(df[name].unique()))
if st.button('Estimate sleep-quality score'):
    model=joblib.load(ROOT/'results/linear_model.joblib')
    score=model.predict(pd.DataFrame([inputs])[FEATURES])[0]
    st.metric('Linear model estimate (dataset scale)',f'{score:.2f}')
    st.caption('Exploratory estimate, not personalized clinical advice; the model may be wrong.')
