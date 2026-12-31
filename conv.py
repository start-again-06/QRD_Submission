import json,numpy as np,pandas as pd,warnings
from sklearn.ensemble import RandomForestRegressor
exec(open('analysis.py').read().split('out={}')[0])
x=build('nifty50.csv'); F=features(x); ok=F.notna().all(axis=1); x,F,y=x[ok],F[ok],np.log(x.rv)[ok]
n=len(x); i0=x.index.searchsorted(pd.Timestamp(OOS))
cl=['d','w','m','nd','nw','iv']
def harx(step):
    h=pd.Series(np.nan,x.index)
    for s in range(500,n,step):
        e=min(s+step,n); A=np.c_[np.ones(s),F[cl].iloc[:s]]; b=np.linalg.lstsq(A,y.iloc[:s],rcond=None)[0]
        v=np.exp(np.c_[np.ones(e-s),F[cl].iloc[s:e]]@b+np.var(y.iloc[:s]-A@b)/2)
        h.iloc[s:e]=np.clip(v,x.rv.iloc[:s].min(),x.rv.iloc[:s].max())
    return qlike(x.rv.iloc[i0:],h.iloc[i0:]).mean()
def rf(trees):
    h=pd.Series(np.nan,x.index)
    for s in range(500,n,22):
        e=min(s+22,n); m=RandomForestRegressor(n_estimators=trees,min_samples_leaf=20,max_features=0.5,random_state=1,n_jobs=-1).fit(F[cl].iloc[:s],y.iloc[:s])
        # same bias correction for every ensemble size, so only the tree count varies
        v=np.exp(m.predict(F[cl].iloc[s:e])+0.25); h.iloc[s:e]=v
    return qlike(x.rv.iloc[i0:],h.iloc[i0:]).mean()
c={'refit':{k:harx(k) for k in [1,5,10,22,44,66,126,252]},'trees':{k:rf(k) for k in [10,25,50,100,200,300,500]}}
json.dump(c,open('conv.json','w'));print(c)
