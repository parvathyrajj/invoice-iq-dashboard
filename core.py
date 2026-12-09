from pathlib import Path
import sqlite3
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
ROOT=Path(__file__).parent
FEATURES=['amount_usd','po_available','line_count','missing_fields']
SQL='''SELECT i.*, s.supplier_name, s.category, p.hitl_required, p.processing_minutes, p.exception_reason
FROM invoices i JOIN suppliers s ON i.supplier_id=s.supplier_id
JOIN processing p ON i.invoice_id=p.invoice_id'''
AGG='''SELECT erp, COUNT(*) AS invoices, SUM(hitl_required) AS hitl,
ROUND(100.0*(1-AVG(hitl_required)),2) AS stp_pct,
ROUND(AVG(processing_minutes),2) AS avg_minutes FROM analytics GROUP BY erp'''
def load():
    raw=pd.read_csv(ROOT/'invoice_raw.csv'); suppliers=pd.read_csv(ROOT/'suppliers.csv'); processing=pd.read_csv(ROOT/'processing.csv',keep_default_na=False)
    clean=raw.drop_duplicates('invoice_id').copy()
    duplicates=len(raw)-len(clean)
    clean['amount_usd']=pd.to_numeric(clean.amount_usd,errors='coerce')
    missing=int(clean.amount_usd.isna().sum())
    normalized=int((clean.erp!=clean.erp.str.strip().str.upper()).sum())
    clean['erp']=clean.erp.str.strip().str.upper()
    clean=clean.dropna(subset=['amount_usd'])
    with sqlite3.connect(':memory:') as conn:
        for name,frame in [('invoices',clean),('suppliers',suppliers),('processing',processing)]: frame.to_sql(name,conn,index=False)
        df=pd.read_sql_query(SQL,conn); df.to_sql('analytics',conn,index=False)
        agg=pd.read_sql_query(AGG,conn)
    df['invoice_date']=pd.to_datetime(df.invoice_date); df['month']=df.invoice_date.dt.strftime('%Y-%m')
    df['outcome']=np.where(df.hitl_required==1,'HITL','Automated')
    return raw,clean,df,agg,{'Duplicates removed':duplicates,'Missing amounts excluded':missing,'ERP values standardized':normalized}
def train(df):
    Xtr,Xte,ytr,yte=train_test_split(df[FEATURES],df.hitl_required,test_size=.2,random_state=42,stratify=df.hitl_required)
    model=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000)); base=DummyClassifier(strategy='most_frequent')
    rows=[]
    for name,m in [('Majority baseline',base),('Logistic regression',model)]:
        m.fit(Xtr,ytr); p=m.predict(Xte)
        rows.append(dict(Model=name,Accuracy=accuracy_score(yte,p),Precision=precision_score(yte,p,zero_division=0),Recall=recall_score(yte,p,zero_division=0),F1=f1_score(yte,p,zero_division=0)))
    return model,pd.DataFrame(rows),confusion_matrix(yte,model.predict(Xte)),len(Xtr),len(Xte)
