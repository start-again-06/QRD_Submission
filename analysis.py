import pandas as pd, numpy as np, warnings, json
from arch import arch_model
from arch.bootstrap import MCS
from sklearn.ensemble import RandomForestRegressor
from scipy import stats
warnings.filterwarnings('ignore')
# special short sessions (Muhurat trading and disaster-recovery drills) are removed
SPECIAL=['2014-10-23','2015-11-11','2016-10-30','2017-10-19','2018-11-07','2019-10-27','2020-11-14','2021-11-04',
 '2022-10-24','2023-11-12','2024-03-02','2024-05-18','2024-11-01','2025-10-21','2026-11-08']
def load(f):
    d=pd.read_csv(f,parse_dates=['Date']).set_index('Date')[['Open','High','Low','Close']]
    return d[~d.index.isin(pd.to_datetime(SPECIAL))]
vix=load('indiavix.csv').Close
MODELS=['EWMA','GARCH','GJR-GARCH','HAR','HAR-L','HAR-X','RF-X']
OOS='2018-01-01'
def build(f):
    d=load(f); d=d['2014-05-14':'2026-12-24']
    o=np.log(d.Open/d.Close.shift()); u=np.log(d.High/d.Open); l=np.log(d.Low/d.Open); c=np.log(d.Close/d.Open)
    x=pd.DataFrame({'r':100*np.log(d.Close/d.Close.shift())})
    gk=0.5*(u-l)**2-(2*np.log(2)-1)*c**2
    x['rv']=1e4*(o**2+gk)
    x['vix']=vix.reindex(d.index).ffill()
    return x.dropna()
def features(x):
    F=pd.DataFrame(index=x.index)
    for n,k in [('d',1),('w',5),('m',22)]: F[n]=np.log(x.rv.rolling(k).mean())
    F['nd']=np.minimum(x.r,0); F['nw']=np.minimum(x.r.rolling(5).mean(),0)
    F['iv']=np.log(x.vix**2/252)
    return F.shift(1)      # only information up to t-1
def run(x,seed=1):
    F=features(x); y=np.log(x.rv); ok=F.notna().all(axis=1)
    x,F,y=x[ok],F[ok],y[ok]; n=len(x); start=500; step=22
    P=pd.DataFrame(index=x.index,columns=MODELS,dtype=float)
    ew=np.empty(n); ew[0]=x.r.iloc[:22].var()
    for t in range(1,n): ew[t]=.94*ew[t-1]+.06*x.r.iloc[t-1]**2
    cols={'HAR':['d','w','m'],'HAR-L':['d','w','m','nd','nw'],'HAR-X':['d','w','m','nd','nw','iv']}
    for s in range(start,n,step):
        e=min(s+step,n)
        c=x.rv.iloc[:s].sum()/ew[:s].sum(); P.iloc[s:e,0]=c*ew[s:e]
        for name,o in [('GARCH',0),('GJR-GARCH',1)]:
            am=arch_model(x.r.iloc[:e],mean='Constant',vol='GARCH',p=1,o=o,q=1,dist='t',rescale=False)
            res=am.fit(last_obs=s,disp='off')
            h=am.fix(res.params).conditional_volatility**2
            c=x.rv.iloc[:s].sum()/h.iloc[:s].sum()
            P.iloc[s:e,MODELS.index(name)]=c*h.iloc[s:e].values
        for name,cl in cols.items():
            A=np.c_[np.ones(s),F[cl].iloc[:s]]; b=np.linalg.lstsq(A,y.iloc[:s],rcond=None)[0]
            s2=np.var(y.iloc[:s]-A@b)
            P.iloc[s:e,MODELS.index(name)]=np.exp(np.c_[np.ones(e-s),F[cl].iloc[s:e]]@b+s2/2)
        cl=cols['HAR-X']
        rf=RandomForestRegressor(n_estimators=300,min_samples_leaf=20,max_features=0.5,random_state=seed,n_jobs=-1,oob_score=True)
        rf.fit(F[cl].iloc[:s],y.iloc[:s]); s2=np.var(y.iloc[:s]-rf.oob_prediction_)
        P.iloc[s:e,MODELS.index('RF-X')]=np.exp(rf.predict(F[cl].iloc[s:e])+s2/2)
    lo=x.rv.expanding().min(); hi=x.rv.expanding().max(); P['_n']=0
    raw=P[MODELS].copy()
    for s in range(start,n,step):
        e=min(s+step,n); P.iloc[s:e,:len(MODELS)]=raw.iloc[s:e].clip(lo.iloc[s-1],hi.iloc[s-1]).values
    run.nclip[len(run.nclip)]=((raw!=P[MODELS])&raw.notna()).sum().to_dict()
    return x,P[MODELS].dropna()
run.nclip={}
def qlike(rv,h): return rv/h-np.log(rv/h)-1
def dm(a,b):
    d=(a-b).values; T=len(d); L=int(4*(T/100)**(2/9)); u=d-d.mean()
    v=u@u/T+2*sum((1-k/(L+1))*(u[k:]@u[:-k])/T for k in range(1,L+1))
    s=d.mean()/np.sqrt(v/T); return s, 2*(1-stats.norm.cdf(abs(s)))
def lr_uc(I,p):
    T=len(I); k=I.sum(); ph=k/T
    ll=lambda q: (T-k)*np.log(1-q)+k*np.log(q)
    return -2*(ll(p)-ll(ph))
def lr_ind(I):
    a=I[:-1];b=I[1:]
    n=np.array([[((a==i)&(b==j)).sum() for j in (0,1)] for i in (0,1)],float)
    p01=n[0,1]/n[0].sum(); p11=n[1,1]/n[1].sum(); p=(n[0,1]+n[1,1])/n.sum()
    xl=lambda k,q: k*np.log(q) if k>0 else 0
    l0=xl(n[0,0]+n[1,0],1-p)+xl(n[0,1]+n[1,1],p)
    l1=xl(n[0,0],1-p01)+xl(n[0,1],p01)+xl(n[1,0],1-p11)+xl(n[1,1],p11)
    return -2*(l0-l1)
def var_test(x,P,m,a):
    z=x.r.reindex(P.index)/np.sqrt(P[m]); V=[];ES=[];
    zv=z.values; idx=P.index.searchsorted(pd.Timestamp(OOS))
    for t in range(idx,len(P)):
        h=zv[:t]; q=np.quantile(h,a); h_sd=np.sqrt(P[m].iloc[t])
        V.append(q*h_sd); ES.append(h[h<=q].mean()*h_sd)
    r=x.r.reindex(P.index).iloc[idx:]; V=np.array(V); ES=np.array(ES); I=(r.values<V).astype(int)
    uc=lr_uc(I,a); cc=uc+lr_ind(I)
    fz=-(I*(V-r.values))/(a*ES)+V/ES+np.log(-ES)-1   # Fissler-Ziegel (FZ0) loss
    return dict(viol=int(I.sum()),rate=100*I.mean(),p_uc=1-stats.chi2.cdf(uc,1),p_cc=1-stats.chi2.cdf(cc,2),fz=fz.mean()),pd.Series(V,r.index),pd.Series(I,r.index)
out={}
for key,f in [('nifty','nifty50.csv'),('bank','niftybank.csv')]:
    x,P=run(build(f)); x.to_csv(f'{key}_data.csv'); P.to_csv(f'{key}_forecasts.csv')
    E=P.loc[OOS:]; rv=x.rv.reindex(E.index)
    Q=pd.DataFrame({m:qlike(rv,E[m]) for m in MODELS}); S=pd.DataFrame({m:(rv-E[m])**2 for m in MODELS})
    mcs=MCS(Q,size=0.10,reps=5000,block_size=22,seed=7); mcs.compute()
    O={'N_total':len(x),'first':str(x.index[0].date()),'last':str(x.index[-1].date()),'N_oos':len(E),'N_burn':len(P)-len(E),
       'QLIKE':Q.mean().to_dict(),'MSE':S.mean().to_dict(),'MCS_p':mcs.pvalues.Pvalue.to_dict(),'MCS_in':list(mcs.included),
       'DM_vs_HAR':{m:dm(Q[m],Q.HAR) for m in MODELS if m!='HAR'},
       'DM_HARX_vs_HARL':dm(Q['HAR-X'],Q['HAR-L']),'DM_RF_vs_HARX':dm(Q['RF-X'],Q['HAR-X'])}
    per={'2018-19':('2018','2019'),'2020':('2020','2020'),'2021-26':('2021','2026')}
    O['periods']={k:{**Q.loc[a:b].mean().to_dict(),'n':len(Q.loc[a:b])} for k,(a,b) in per.items()}
    lag=x.vix.shift(1).reindex(E.index); cut=x.vix.loc[:'2017'].quantile([1/3,2/3]).values
    reg=pd.cut(lag,[0,cut[0],cut[1],999],labels=['Low','Mid','High'])
    O['cuts']=cut.tolist(); O['regimes']={k:{**Q[reg==k].mean().to_dict(),'n':int((reg==k).sum())} for k in ['Low','Mid','High']}
    r2=x.r.reindex(E.index)**2
    O['QLIKE_r2']={m:float((r2/E[m]+np.log(E[m])).mean()) for m in MODELS}
    O['VaR']={f'{int(a*100)}':{m:var_test(x,P,m,a)[0] for m in MODELS} for a in (0.01,0.05)}
    O['desc']={c:dict(mean=x[c].mean(),sd=x[c].std(),min=x[c].min(),max=x[c].max(),skew=x[c].skew(),kurt=x[c].kurt()+3) for c in ['r','rv','vix']}
    O['desc']['logrv']=dict(mean=np.log(x.rv).mean(),sd=np.log(x.rv).std(),min=np.log(x.rv).min(),max=np.log(x.rv).max(),skew=np.log(x.rv).skew(),kurt=np.log(x.rv).kurt()+3)
    out[key]=O
out['nclip']=run.nclip
json.dump(out,open('results.json','w'),indent=1,default=float)
