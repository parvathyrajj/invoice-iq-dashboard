import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from core import load,train,FEATURES,SQL,AGG
st.set_page_config(page_title='Invoice IQ',page_icon='📊',layout='wide')
@st.cache_data
def get_data(): return load()
raw,clean,df,agg,quality=get_data()
@st.cache_resource
def get_model(): return train(get_data()[2])
model,metrics,cm,ntrain,ntest=get_model()
st.sidebar.title('Invoice IQ')
st.sidebar.caption('Automation intelligence • Internal proof of concept')
page=st.sidebar.radio('Navigate',['Overview','Data quality','Exception analysis','SQL & statistics','Predict invoice','Model performance'])
st.sidebar.info('Synthetic data only. Not validated for production use.')
st.title(page)
st.caption('Intelligent Invoice Processing Analytics & Predictive Exception Management')
if page in ['Overview','Exception analysis']:
    c=st.columns(4)
    months=c[0].multiselect('Month',sorted(df.month.unique()))
    erps=c[1].multiselect('ERP',sorted(df.erp.unique()))
    suppliers=c[2].multiselect('Supplier',sorted(df.supplier_name.unique()))
    outcomes=c[3].multiselect('Outcome',['Automated','HITL'])
    d=df.copy()
    for col,vals in [('month',months),('erp',erps),('supplier_name',suppliers),('outcome',outcomes)]:
        if vals: d=d[d[col].isin(vals)]
    if d.empty: st.warning('No matching records. Change filters.'); st.stop()
    k=st.columns(4); k[0].metric('Invoices',f'{len(d):,}'); k[1].metric('STP rate',f'{100*(1-d.hitl_required.mean()):.1f}%'); k[2].metric('HITL required',int(d.hitl_required.sum())); k[3].metric('Average processing time',f'{d.processing_minutes.mean():.2f} min')
    if page=='Overview':
        a,b=st.columns(2)
        a.plotly_chart(px.bar(d.groupby(['month','outcome']).size().reset_index(name='Invoices'),x='month',y='Invoices',color='outcome',title='Monthly processing volume'),use_container_width=True)
        b.plotly_chart(px.pie(d,names='outcome',hole=.6,title='Processing outcomes'),use_container_width=True)
        st.plotly_chart(px.bar(d.groupby(['erp','outcome']).size().reset_index(name='Invoices'),x='erp',y='Invoices',color='outcome',title='ERP comparison'),use_container_width=True)
    else:
        a,b=st.columns(2)
        reasons=d[d.hitl_required==1].groupby('exception_reason').size().reset_index(name='Invoices').sort_values('Invoices')
        a.plotly_chart(px.bar(reasons,x='Invoices',y='exception_reason',orientation='h',title='Exception categories'),use_container_width=True)
        rates=d.groupby('supplier_name').hitl_required.agg(['mean','size']).reset_index(); rates['HITL %']=rates['mean']*100
        b.plotly_chart(px.bar(rates.sort_values('HITL %'),x='HITL %',y='supplier_name',orientation='h',hover_data=['size'],title='Supplier exception rates'),use_container_width=True)
    st.dataframe(d,use_container_width=True,hide_index=True); st.download_button('Download filtered CSV',d.to_csv(index=False),'filtered.csv')
elif page=='Data quality':
    a,b=st.columns(2); a.metric('Raw records',len(raw)); b.metric('Clean records',len(clean))
    st.dataframe(pd.DataFrame(list(quality.items()),columns=['Cleaning action','Count']),hide_index=True)
    st.subheader('Raw preview'); st.dataframe(raw.head(30)); st.subheader('Cleaned preview'); st.dataframe(clean.head(30)); st.download_button('Download cleaned CSV',clean.to_csv(index=False),'cleaned.csv')
elif page=='SQL & statistics':
    st.subheader('SQL joins'); st.code(SQL,language='sql'); st.subheader('SQL aggregations'); st.code(AGG,language='sql'); st.dataframe(agg,hide_index=True)
    st.subheader('Descriptive statistics'); st.dataframe(df[['amount_usd','line_count','processing_minutes']].describe()); st.write('Median processing time:',float(np.median(df.processing_minutes)))
    st.plotly_chart(px.imshow(df[FEATURES+['hitl_required','processing_minutes']].corr(),color_continuous_scale='RdBu_r',zmin=-1,zmax=1,title='Correlation matrix'),use_container_width=True)
elif page=='Predict invoice':
    st.write('Estimate HITL risk using four fields available before processing outcomes are known.')
    with st.form('predict'):
        a,b=st.columns(2); amount=a.number_input('Invoice amount (USD)',min_value=0.,value=2500.); po=b.selectbox('PO available',['Yes','No']); lines=a.number_input('Line count',min_value=1,value=5); missing=b.number_input('Missing mandatory fields',min_value=0,value=0); submit=st.form_submit_button('Predict exception risk')
    if submit:
        sample=pd.DataFrame([[amount,int(po=='Yes'),lines,missing]],columns=FEATURES); risk=model.predict_proba(sample)[0,1]; st.metric('Estimated HITL probability',f'{risk:.1%}'); st.progress(float(risk)); st.write('Predicted class:', 'HITL' if risk>=.5 else 'Automated'); st.caption('Model uses a 0.5 threshold; mandatory validations still apply.')
else:
    st.write(f'Training records: {ntrain:,} | Held-out test records: {ntest:,}'); st.dataframe(metrics.style.format({c:'{:.1%}' for c in ['Accuracy','Precision','Recall','F1']}),hide_index=True)
    st.plotly_chart(px.bar(metrics.melt(id_vars='Model',var_name='Metric',value_name='Score'),x='Metric',y='Score',color='Model',barmode='group',title='Baseline versus trained model'),use_container_width=True)
    st.subheader('Confusion matrix'); st.dataframe(pd.DataFrame(cm,index=['Actual automated','Actual HITL'],columns=['Predicted automated','Predicted HITL'])); st.warning('Synthetic outcomes reflect simulated patterns. Real-world performance is unknown; reviewer acceptance criteria are pending.')
