import json,numpy as np,pandas as pd,warnings,matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,Rectangle
exec(open('analysis.py').read().split('out={}')[0])
plt.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix','font.size':9,'axes.linewidth':.8,'xtick.direction':'in','ytick.direction':'in','legend.fontsize':6,'legend.title_fontsize':6,'legend.handlelength':1.4,'legend.handletextpad':.5,'legend.columnspacing':1.0,'legend.borderpad':.3,'legend.labelspacing':.3,'legend.edgecolor':'black','legend.fancybox':False,'savefig.dpi':300,'savefig.bbox':'tight'})
R=json.load(open('results.json')); C=json.load(open('conv.json'))
D={k:(pd.read_csv(f'{k}_data.csv',index_col=0,parse_dates=True),pd.read_csv(f'{k}_forecasts.csv',index_col=0,parse_dates=True)) for k in ['nifty','bank']}
def lab(ax,s,x=-.17): ax.text(x,1.0,s,transform=ax.transAxes,fontsize=12,va='top')
def grid(ax): ax.grid(color='0.85',lw=.6); ax.set_axisbelow(True)
# Fig 2 sensitivity
fig,axs=plt.subplots(2,1,figsize=(3.3,4.2))
for ax,key,sel,xl,s in [(axs[0],'refit','22','Re-estimation interval (days), HAR-X','a)'),(axs[1],'trees','300','Number of trees, RF-X','b)')]:
    k=list(C[key]); v=[C[key][i] for i in k]; xx=[int(i) for i in k]
    ax.plot(xx,v,'ko',ms=3.5); ax.plot(int(sel),C[key][sel],'ro',ms=4.5); ax.set_ylim(.25,.50); ax.set_xlabel(xl); ax.set_ylabel('Mean QLIKE'); grid(ax); lab(ax,s,-.22)
fig.tight_layout(h_pad=1.2); fig.savefig('fig1.pdf'); plt.close()
# Fig 3 multi-panel forecasts
x,P=D['nifty']; ann=lambda v: np.sqrt(252*v)
fig=plt.figure(figsize=(7,6.6))
panels=[('a)','2018-01-01','2019-12-31','Pre-pandemic\n2018–2019'),('b)','2020-01-01','2020-12-31','COVID-19\ncrisis\n2020'),('c)','2024-01-01','2024-12-31','General\nelection year\n2024')]
for i,(s,a,b,t) in enumerate(panels):
    y0=.69-i*.31; ax=fig.add_axes([.09,y0+.035,.68,.225])
    ax.plot(ann(x.rv.loc[a:b]),color='0.6',lw=.8,label='Range-based proxy')
    for m,c in [('GJR-GARCH','tab:blue'),('HAR-X','red'),('RF-X','black')]: ax.plot(ann(P[m].loc[a:b]),color=c,lw=.9,label=m,ls='--' if m=='RF-X' else '-')
    ax.set_yscale('log'); ax.set_yticks([5,10,20,40,80,160]); ax.set_yticklabels([5,10,20,40,80,160]); ax.minorticks_off(); ax.set_ylim(3,220 if i==1 else 100); ax.set_ylabel('Volatility (% p.a.)'); grid(ax); ax.tick_params(labelsize=7.5)
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter('%b %Y')); ax.xaxis.set_major_locator(matplotlib.dates.MonthLocator(bymonth=[1,7] if i==0 else [1,4,7,10]))
    fig.add_artist(Rectangle((.005,y0),.99,.29,fill=False,ls='--',lw=1.2,transform=fig.transFigure)); fig.add_artist(plt.Line2D([.79,.79],[y0,y0+.29],ls=':',color='black',lw=.9,transform=fig.transFigure))
    fig.text(.892,y0+.145,t,ha='center',va='center',fontsize=11); fig.text(.015,y0+.262,s,fontsize=13)
    if i==0: h,l=ax.get_legend_handles_labels()
fig.legend(h,l,loc='lower center',ncol=4,bbox_to_anchor=(.45,.015),fontsize=7); fig.savefig('fig2.pdf'); plt.close()
# Fig 4 yearly QLIKE ; Fig 5 VIX decile
sty={'GARCH':('k','o'),'GJR-GARCH':('tab:blue','^'),'HAR':('tab:green','v'),'HAR-X':('red','s'),'RF-X':('tab:purple','D')}
def pan(fn,group,xl,ylim,loc='upper right'):
    fig,axs=plt.subplots(2,1,figsize=(3.3,4.6))
    for ax,k,s,t in zip(axs,['nifty','bank'],['a)','b)'],['NIFTY 50','NIFTY Bank']):
        x,P=D[k]; E=P.loc[OOS:]; rv=x.rv.reindex(E.index); g=group(x,E)
        for m,(c,mk) in sty.items():
            v=qlike(rv,E[m]).groupby(g,observed=True).mean(); ax.plot(v.index,v.values,color=c,marker=mk,ms=3,lw=.8,label=m)
        ax.set_ylim(*ylim); ax.set_ylabel('Mean QLIKE'); ax.set_xlabel(xl); grid(ax); ax.legend(ncol=2,loc=loc,title=t,title_fontsize=6); lab(ax,s,-.2)
        ax.set_xticks(sorted(g.unique())); ax.tick_params(axis='x',labelsize=7)
    fig.tight_layout(h_pad=1.2); fig.savefig(fn); plt.close()
    return None
pan('fig3.pdf',lambda x,E: pd.Series(E.index.year,E.index),'Year',(.15,1.7))
pan('fig4.pdf',lambda x,E: pd.Series(pd.qcut(x.vix.shift(1).reindex(E.index),10,labels=False)+1,E.index),'Decile of previous-day India VIX',(.15,1.7),loc='upper left')
# Fig 6 VaR, plus DM test on FZ loss
x,P=D['nifty']; fig,axs=plt.subplots(2,1,figsize=(3.5,3.6),sharex=True)
for ax,m,s in zip(axs,['GARCH','HAR-X'],['a)','b)']):
    st,V,I=var_test(x,P,m,.01); r=x.r.reindex(V.index)
    ax.plot(r,color='0.65',lw=.6,label='Daily return'); ax.plot(V,color='black',lw=.9,label=f'1% VaR, {m}'); ax.plot(r[I==1],'ro',ms=3,label=f'Exceedances ({st["viol"]})')
    ax.set_ylim(-15,10); ax.set_ylabel('Return (%)'); grid(ax); ax.legend(loc='lower right',ncol=1,fontsize=5.2); lab(ax,s,-.17); ax.xaxis.set_major_locator(matplotlib.dates.YearLocator(2))
fig.tight_layout(); fig.savefig('fig5.pdf'); plt.close()
def fzs(x,P,m,a):
    st,V,I=var_test(x,P,m,a); z=(x.r.reindex(P.index)/np.sqrt(P[m])).values; idx=P.index.searchsorted(pd.Timestamp(OOS)); ES=[]
    for t in range(idx,len(P)):
        h=z[:t]; q=np.quantile(h,a); ES.append(h[h<=q].mean()*np.sqrt(P[m].iloc[t]))
    ES=pd.Series(ES,V.index); r=x.r.reindex(V.index)
    return -(I*(V-r))/(a*ES)+V/ES+np.log(-ES)-1
for k,(x,P) in D.items():
    for a in (.01,.05):
        base=fzs(x,P,'HAR-X',a)
        print(k,a,{m:round(dm(base,fzs(x,P,m,a))[1],3) for m in MODELS if m!='HAR-X'})
    E=P.loc[OOS:]; rv=x.rv.reindex(E.index); d=qlike(rv,E['HAR-X'])-qlike(rv,E['HAR'])
    ex=d[d.index.year!=2020]; print(k,'ex2020 QLIKE',{m:round(qlike(rv,E[m])[E.index.year!=2020].mean(),4) for m in MODELS}, 'DM HARX-HAR ex2020',dm(qlike(rv,E['HAR-X'])[E.index.year!=2020],qlike(rv,E['HAR'])[E.index.year!=2020]),'DM HARX-HARL ex2020',dm(qlike(rv,E['HAR-X'])[E.index.year!=2020],qlike(rv,E['HAR-L'])[E.index.year!=2020]))
x,P=D['nifty']; A=np.c_[np.ones(len(x)),features(x)[['d','w','m','nd','nw','iv']]]; ok=~np.isnan(A).any(axis=1)
y=np.log(x.rv.values)[ok]; A=A[ok]; b=np.linalg.lstsq(A,y,rcond=None)[0]; e=y-A@b
S=sum((1-k/23)*((A[k:]*e[k:,None]).T@(A[:-k]*e[:-k,None])) for k in range(1,23)); S=(A*e[:,None]).T@(A*e[:,None])+S+S.T
Bi=np.linalg.inv(A.T@A); se=np.sqrt(np.diag(Bi@S@Bi)); print('coef',b.round(3),'t',(b/se).round(2),'R2',1-e.var()/y.var(),len(y))
