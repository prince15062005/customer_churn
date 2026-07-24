import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="Customer Churn", page_icon="🔁", layout="wide")
st.title("🔁 Customer Churn Dashboard")
st.caption("Estimate customer churn risk and inspect customer segments.")
rng=np.random.default_rng(11); n=1200; tenure=rng.integers(1,73,n); charges=rng.normal(75,25,n).clip(20,180); contract=rng.choice(["Month-to-month","One year","Two year"],n,p=[.55,.25,.2]); internet=rng.choice(["DSL","Fiber optic","No"],n,p=[.35,.45,.2]); logit=1.8-.045*tenure+.012*charges+(contract=="Month-to-month")*1+(internet=="Fiber optic")*.35
df=pd.DataFrame({"Tenure":tenure,"MonthlyCharges":charges.round(2),"Contract":contract,"InternetService":internet,"Churn":(rng.random(n)<1/(1+np.exp(-logit))).astype(int)})
y=df.pop("Churn"); X=pd.get_dummies(df,drop_first=True); Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,stratify=y,random_state=42); model=LogisticRegression(max_iter=1000,class_weight="balanced").fit(Xtr,ytr)
c1,c2=st.columns(2); c1.metric("Model accuracy",f"{model.score(Xte,yte):.1%}"); c2.metric("Overall churn rate",f"{y.mean():.1%}")
st.subheader("Churn by contract"); st.bar_chart(pd.DataFrame({"Churn rate":df.assign(Churn=y).groupby("Contract").Churn.mean()}))
st.subheader("Check an individual customer")
a,b,c=st.columns(3); t=a.slider("Tenure (months)",1,72,12); m=b.slider("Monthly charges",20,180,90); con=c.selectbox("Contract",["Month-to-month","One year","Two year"])
row=pd.DataFrame({"Tenure":[t],"MonthlyCharges":[m],"Contract":[con],"InternetService":["Fiber optic"]}); row=pd.get_dummies(row,drop_first=True).reindex(columns=X.columns,fill_value=0); st.metric("Estimated churn probability",f"{model.predict_proba(row)[0,1]:.1%}")
