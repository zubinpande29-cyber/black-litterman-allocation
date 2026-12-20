"""Black-Litterman allocation: static comparison, walk-forward backtest, sensitivity. Run: python3 black_litterman.py"""
import os, json, numpy as np, pandas as pd, yfinance as yf
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
D = os.path.dirname(os.path.abspath(__file__)); os.chdir(D)
T = ["SPY","EFA","EEM","IWM","TLT","LQD","GLD","VNQ"]; N = len(T)
# APPROXIMATE ASSUMPTION: static market-cap-style weights from rough ETF AUM / asset-class size proxies (not sourced data)
W_MKT = pd.Series([.32,.16,.07,.05,.12,.12,.06,.10], index=T); W_MKT /= W_MKT.sum()
LAM, TAU, COST, WIN = 2.5, 0.05, 0.0002, 1260  # risk aversion, tau, 2bps, 5y daily window
px_path = "prices_raw.csv"
if not os.path.exists(px_path):
    yf.download(T, start="2005-01-01", auto_adjust=True, progress=False)["Close"].to_csv(px_path)
px = pd.read_csv(px_path, index_col=0, parse_dates=True)[T].dropna()
ret = px.pct_change().dropna()
print("Data", px.index[0].date(), px.index[-1].date(), len(ret))

def cov(r): return pd.DataFrame(LedoitWolf().fit(r.values).covariance_*252, index=T, columns=T)
def pi_eq(S, w=W_MKT): return LAM*S@w
def views(prices_past):
    """Momentum view generator: uses only prices up to rebalance date. 12m (252d) momentum sign."""
    m = prices_past.iloc[-1]/prices_past.iloc[-253]-1
    P=[];Q=[];names=[]
    for a,q in [("GLD",.03),("TLT",.03),("SPY",.03)]:
        p=np.zeros(N); p[T.index(a)]=1; P.append(p); Q.append(q*np.sign(m[a])); names.append(f"{a} abs {'up' if m[a]>0 else 'down'} 3%")
    for a,b,q in [("EEM","EFA",.02),("IWM","SPY",.01)]:
        p=np.zeros(N); p[T.index(a)]=1; p[T.index(b)]=-1; P.append(p); Q.append(q*np.sign(m[a]-m[b])); names.append(f"{a}-{b} rel {'+' if m[a]>m[b] else '-'}{int(q*100)}%")
    return np.array(P), np.array(Q), names
def bl(S, P, Q, conf, tau=TAU):
    pi = pi_eq(S); tS = tau*S.values
    Om = np.diag(np.diag(P@tS@P.T)) * (1-min(conf,.999))/min(conf,.999)   # Idzorek-style diagonal Omega
    A = np.linalg.inv(np.linalg.inv(tS) + P.T@np.linalg.inv(Om)@P)
    mu = A@(np.linalg.inv(tS)@pi.values + P.T@np.linalg.inv(Om)@Q)
    return pd.Series(mu, index=T), pi
def mv(mu, S, long_only=True):
    if not long_only:
        w = np.linalg.solve(S.values, mu.values)/LAM; return pd.Series(w, index=T)
    f = lambda w: -(w@mu.values - LAM/2*w@S.values@w)
    r = minimize(f, np.ones(N)/N, bounds=[(0,1)]*N, constraints={"type":"eq","fun":lambda w:w.sum()-1}, method="SLSQP")
    return pd.Series(r.x, index=T)
def stats(w): return dict(max_w=w.abs().max(), eff_n=1/np.sum((w/w.sum())**2))

# ---- static comparison at last date, 5y window
r5 = ret.iloc[-WIN:]; S = cov(r5); P,Q,vn = views(px)
hist = r5.mean()*252
rows = {"Market":W_MKT, "MV raw hist (long-only)":mv(hist,S), "MV raw hist (unconstrained)":mv(hist,S,False)}
mu50,pi = bl(S,P,Q,.5); rows["MV on BL posterior (long-only)"]=mv(mu50,S)
for c in (.25,.5,1.0): rows[f"BL conf {int(c*100)}%"] = mv(bl(S,P,Q,c)[0], S)
# perturbation stability: rerun with window shifted 1 quarter back -> turnover of weights
r5b = ret.iloc[-WIN-63:-63]; Sb = cov(r5b); Pb,Qb,_ = views(px.loc[:r5b.index[-1]])
alt = {"MV raw hist (long-only)":mv(r5b.mean()*252,Sb), "BL conf 50%":mv(bl(Sb,Pb,Qb,.5)[0],Sb)}
tab=[]
for k,w in rows.items():
    s=stats(w); ref = alt.get(k) if k in alt else (alt["BL conf 50%"] if k.startswith("BL") else None)
    tab.append(dict(portfolio=k, max_weight=s["max_w"], eff_N=s["eff_n"], turnover_vs_prior_quarter=(np.abs(w-ref).sum()/2 if ref is not None else np.nan)))
tab=pd.DataFrame(tab); W=pd.DataFrame(rows).round(4); W.to_csv("static_weights.csv"); tab.to_csv("static_stability.csv",index=False)
print("Views:",vn,"\n",W,"\n",tab.round(3)); print("pi:",pi.round(4).to_dict(),"\nmu50:",mu50.round(4).to_dict())

# ---- walk-forward backtest
dates = ret.index; reb = [d for d in dates[WIN:] if False]
idx = list(range(WIN, len(dates)))
q_ends = pd.Series(dates[idx]).groupby([dates[idx].year, dates[idx].quarter]).first().values  # first trading day of each quarter
q_ends = pd.DatetimeIndex(q_ends)
cache={}
for d in q_ends:
    i = dates.get_loc(d); past = ret.iloc[i-WIN:i]   # strictly before d
    S_ = cov(past); pp = px.iloc[:i]  # prices through day before d
    cache[d]=(S_, past.mean()*252, views(pp))
def backtest(kind, conf=.5, tau=TAU):
    port=[]; w=None; tot=0; rets=[]; prev_end=None
    ri = ret.loc[q_ends[0]:]
    tgt_dates=set(q_ends); w=None
    for d,row in ri.iterrows():
        if d in tgt_dates:
            S_,mh,(P_,Q_,_) = cache[d]
            if kind=="mkt": t=W_MKT
            elif kind=="eq": t=pd.Series(1/N,index=T)
            elif kind=="mv": t=mv(mh,S_)
            else: t=mv(bl(S_,P_,Q_,conf,tau)[0], S_)
            to = np.abs(t-w).sum() if w is not None else 0
            w=t.copy(); cost=to*COST; tot+=to
            rets.append((d,cost)); 
            cur=[-cost]
        r_=float(w@row); w=w*(1+row)/(1+r_)
        port.append((d,r_-(cost if d in tgt_dates else 0)))
    s=pd.Series(dict(port)); return s, tot/len(q_ends)
def perf(s,to):
    eq=(1+s).cumprod(); yrs=len(s)/252
    return dict(ann_ret=eq.iloc[-1]**(1/yrs)-1, ann_vol=s.std()*np.sqrt(252), sharpe=s.mean()/s.std()*np.sqrt(252), max_dd=(eq/eq.cummax()-1).min(), avg_q_turnover=to)
res={}; curves={}
for name,(k,c) in {"Market":("mkt",0),"Equal weight":("eq",0),"MV raw hist":("mv",0),"BL 25%":("bl",.25),"BL 50%":("bl",.5),"BL 100%":("bl",.999)}.items():
    s,to=backtest(k,c); res[name]=perf(s,to); curves[name]=(1+s).cumprod()
R=pd.DataFrame(res).T; R.to_csv("backtest_results.csv"); print(R.round(4)); print("Backtest",curves["Market"].index[0].date(),"->",curves["Market"].index[-1].date(),"rebalances",len(q_ends))
# ---- sensitivity
taus=[.01,.05,.1,.25]; confs=[.1,.25,.5,.75,.99]; sh=pd.DataFrame(index=taus,columns=confs,dtype=float); tu=sh.copy()
for t in taus:
    for c in confs:
        s,to=backtest("bl",c,t); p=perf(s,to); sh.loc[t,c]=p["sharpe"]; tu.loc[t,c]=to
sh.to_csv("sens_sharpe.csv"); tu.to_csv("sens_turnover.csv"); print("Sharpe sens\n",sh.round(3),"\nTurnover sens\n",tu.round(3))
# ---- charts
fig,ax=plt.subplots(1,2,figsize=(13,4.8))
cols=["Market","MV raw hist (long-only)","MV raw hist (unconstrained)","BL conf 25%","BL conf 50%","BL conf 100%"]
W[cols].T.plot.bar(stacked=False,ax=ax[0],width=.85,colormap="tab10"); ax[0].set_title("Weights by method (latest date)"); ax[0].legend(ncol=4,fontsize=7); ax[0].tick_params(axis='x',labelsize=7,rotation=25)
(W[["BL conf 25%","BL conf 50%","BL conf 100%"]].sub(W["Market"],axis=0)).plot.bar(ax=ax[1]); ax[1].set_title("BL weight change vs market weights\n(views: "+"; ".join(vn)+")",fontsize=7); ax[1].axhline(0,c="k",lw=.5)
plt.tight_layout(); plt.savefig("weights_vs_views.png",dpi=130); plt.close()
fig,ax=plt.subplots(1,2,figsize=(13,4.8))
for k,v in curves.items(): ax[0].plot(v.index,v.values,label=k,lw=1.3)
ax[0].set_title("Walk-forward equity curves, net of 2 bps costs"); ax[0].legend(fontsize=8); ax[0].set_yscale("log")
im=ax[1].imshow(sh.values.astype(float),cmap="viridis",aspect="auto"); ax[1].set_xticks(range(len(confs)),[f"{int(c*100)}%" for c in confs]); ax[1].set_yticks(range(len(taus)),taus)
for i in range(len(taus)):
    for j in range(len(confs)): ax[1].text(j,i,f"{sh.values[i,j]:.2f}",ha="center",va="center",color="w",fontsize=9)
ax[1].set_xlabel("view confidence"); ax[1].set_ylabel("tau"); ax[1].set_title("Backtest Sharpe: tau x confidence")
plt.tight_layout(); plt.savefig("backtest_and_sensitivity.png",dpi=130)
