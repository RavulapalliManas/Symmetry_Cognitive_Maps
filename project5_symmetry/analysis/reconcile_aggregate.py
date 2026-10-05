import csv, glob, collections, numpy as np, sys
sys.path.insert(0,'/tmp/rec')
from scipy.optimize import curve_fit
def half_lag(x,y):  # P.half_lag, verbatim logic
    x,y=np.asarray(x,float),np.asarray(y,float); ok=np.isfinite(x)&np.isfinite(y); x,y=x[ok],y[ok]
    if not len(x) or y[0]<0.5: return np.nan
    for i in range(1,len(x)):
        if y[i]<0.5: return float(x[i-1]+(y[i-1]-0.5)/(y[i-1]-y[i])*(x[i]-x[i-1]))
    return np.inf
def fitO(lag,rho):  # O.fit_retention, verbatim logic
    x,y=np.asarray(lag,float),np.asarray(rho,float); g=np.isfinite(x)&np.isfinite(y); x,y=x[g],y[g]
    if len(x)<4: return np.nan
    f=lambda t,p,a,lt: p+a*np.exp(-t/np.exp(lt))
    try: p,_=curve_fit(f,x,y,p0=(y[-1],y[0]-y[-1],np.log(5)),bounds=([-np.inf,-np.inf,np.log(.01)],[np.inf,np.inf,np.log(1e6)]),maxfev=20000)
    except Exception: return np.nan
    return float(np.exp(p[2]))
rows=[r for f in sorted(glob.glob('/tmp/rec/configs_s*.csv')) for r in csv.DictReader(open(f))]
fl=lambda v: float(v) if v not in ('',None,'nan') else np.nan
seeds=sorted({r['seed'] for r in rows}); print('seeds',seeds)
by=collections.defaultdict(list)
for r in rows: by[r['config']].append(r)
out=[]; summ=[]
for c,rs in by.items():
    bins=sorted({(int(r['lo']),r['hi']) for r in rs}, key=lambda b:b[0])
    per_seed=collections.defaultdict(list)
    for (lo,hi) in bins:
        b=[r for r in rs if int(r['lo'])==lo and r['hi']==hi]
        R=np.array([fl(r['R']) for r in b]); F=np.array([fl(r['F']) for r in b]); B=np.array([fl(r['B']) for r in b])
        rho=np.array([fl(r['rho']) for r in b]); n=np.array([fl(r['n_scored']) for r in b]); lag=np.array([fl(r['lag_mean']) for r in b])
        rho_unit=(R-0.5)/(1-0.5)   # common normalisation F=0.5, B=1
        out.append(dict(config=c,factor=b[0]['factor'],decoder=b[0]['decoder'],H=b[0]['H'],lag_def=b[0]['lag_def'],ceiling=b[0]['ceiling'],
            lo=lo,hi=hi,n_networks=int(np.isfinite(R).sum()),n_scored_median=np.nanmedian(n) if np.isfinite(n).any() else np.nan,
            lag_mean=np.nanmean(lag) if np.isfinite(lag).any() else np.nan,
            R_mean=np.nanmean(R) if np.isfinite(R).any() else np.nan, R_min=np.nanmin(R) if np.isfinite(R).any() else np.nan, R_max=np.nanmax(R) if np.isfinite(R).any() else np.nan,
            F_mean=np.nanmean(F) if np.isfinite(F).any() else np.nan, B_mean=np.nanmean(B) if np.isfinite(B).any() else np.nan,
            rho_own_mean=np.nanmean(rho) if np.isfinite(rho).any() else np.nan, rho_F05_B1_mean=np.nanmean(rho_unit) if np.isfinite(rho_unit).any() else np.nan,
            thinned=any(r.get('thinned')=='True' for r in b)))
        for r in b: per_seed[r['seed']].append((fl(r['lag_mean']),fl(r['rho']),(fl(r['R'])-0.5)/0.5, fl(r['n_scored'])))
    hl,hlu,tau=[],[],[]
    for s,v in per_seed.items():
        v=[x for x in v if np.isfinite(x[0])]
        if c.startswith('P0_replica'): v=[x for x in v if x[3]>=50]
        hl.append(half_lag([x[0] for x in v],[x[1] for x in v])); hlu.append(half_lag([x[0] for x in v],[x[2] for x in v]))
        tau.append(fitO([x[0] for x in v],[x[1] for x in v]))
    summ.append(dict(config=c,factor=rs[0]['factor'],n_networks=len(per_seed),half_lag_own_rho_mean=np.nanmean(hl),half_lag_F05_mean=np.nanmean(hlu),tauO_fit_median=np.nanmedian(tau)))
def w(p,rs):
    k=list(rs[0]); f=open(p,'w',newline=''); W=csv.DictWriter(f,fieldnames=k); W.writeheader(); W.writerows(rs)
w('/tmp/rec/reconcile_bins_mean.csv',out); w('/tmp/rec/reconcile_summary.csv',summ)
for o in out:
    if o['hi'] in ('2','5','10','20','40','inf') and o['config'][:2]!='P0' or o['config'].startswith('P0c'):
        pass
for c in by:
    xs=[o for o in out if o['config']==c]
    s=[x for x in summ if x['config']==c][0]
    print(f"{c:30s}", ' '.join(f"{o['R_mean']:.3f}" if np.isfinite(o['R_mean']) else '  -  ' for o in xs), '| rho', ' '.join(f"{o['rho_own_mean']:.2f}" if np.isfinite(o['rho_own_mean']) else ' - ' for o in xs), '| hl %.1f hlF %.1f tau %.1f'%(s['half_lag_own_rho_mean'],s['half_lag_F05_mean'],s['tauO_fit_median']))
