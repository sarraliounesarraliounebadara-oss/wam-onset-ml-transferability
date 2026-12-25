import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
from pathlib import Path
import itertools, warnings
import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.exceptions import ConvergenceWarning
from concurrent.futures import ProcessPoolExecutor
ROOT=Path(__file__).resolve().parent
FEATURES=['AEJ','TEJ','AEW','WAM_u','WAM_v','Shear','GradT']
MODELS=['CANRCM4','HIRHAM5','RACMO22T','RCA4']
GRID=list(itertools.product([(10,5),(5,),(3,),(2,),(1,)], [.1,.5,1,5,10], ['relu','tanh']))
SEEDS=(0,1)

def predict(X,y,tr,te,cfg):
    s=StandardScaler().fit(X[tr]); a=s.transform(X[tr]); b=s.transform(X[te]); mu=y[tr].mean(); sd=y[tr].std(); sd=sd or 1
    ps=[]; fails=0
    for seed in SEEDS:
        m=MLPRegressor(hidden_layer_sizes=cfg[0],alpha=cfg[1],activation=cfg[2],solver='lbfgs',tol=0.001,max_iter=100,random_state=seed)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always',ConvergenceWarning); m.fit(a,(y[tr]-mu)/sd)
        fails+=sum(issubclass(v.category,ConvergenceWarning) for v in w)
        ps.append(m.predict(b)*sd+mu)
    return np.mean(ps,axis=0),fails

def run(model):
    annual=pd.read_csv(ROOT/'annual_predictors_AMJ.csv'); raw=pd.read_csv(ROOT/'RAW_onset_annual.csv'); raw=raw[(raw.Period=='eval')&(raw.Model==model)].sort_values('Year'); g=annual[annual.Dataset==model].sort_values('Year'); X=g[FEATURES].to_numpy(); y=raw.CHIRPS.to_numpy(); years=g.Year.to_numpy(); assert len(y)==17 and np.array_equal(years,raw.Year) and np.isfinite(X).all() and np.isfinite(y).all()
    n=len(y); ids=np.arange(n); rows=[]; scores=[]; fails=0
    # Cache inner fits: each pair of held-out years has the same training set.
    cache=np.empty((len(GRID),n,n)); cache.fill(np.nan)
    for c,cfg in enumerate(GRID):
        for i,j in itertools.combinations(ids,2):
            tr=ids[(ids!=i)&(ids!=j)]; p,f=predict(X,y,tr,np.array([i,j]),cfg); fails+=f; cache[c,i,j]=p[1]; cache[c,j,i]=p[0]
    for i in ids:
        tr=ids[ids!=i]; te=np.array([i]); mae=np.abs(cache[:,i,tr]-y[tr]).mean(axis=1); best=int(np.argmin(mae)); cfg=GRID[best]; p,f=predict(X,y,tr,te,cfg); fails+=f; q,f=predict(X,y,tr,te,((10,5),.5,'relu')); fails+=f
        rows.append((model,years[i],y[i],p[0],q[0],y[tr].mean(),raw.RAW.iloc[i],str(cfg[0]),cfg[1],cfg[2],mae[best]))
        for c,(arch,alpha,act) in enumerate(GRID): scores.append((model,years[i],str(arch),alpha,act,mae[c]))
    print(model,'convergence warnings',fails,flush=True)
    return rows,scores,fails

def main():
    with ProcessPoolExecutor(max_workers=4) as ex: results=list(ex.map(run,MODELS))
    p=pd.DataFrame([r for a,b,c in results for r in a],columns=['Model','Year','Observed','Nested_MLP','Fixed_MLP','Climatology','RAW','Architecture','Alpha','Activation','Inner_MAE']); p.to_csv(ROOT/'MLP_nested_predictions.csv',index=False)
    pd.DataFrame([r for a,b,c in results for r in b],columns=['Model','Outer_year','Architecture','Alpha','Activation','Inner_MAE']).to_csv(ROOT/'MLP_nested_inner_scores.csv',index=False)
    pd.DataFrame({'Model':MODELS,'Convergence_warnings':[c for a,b,c in results]}).to_csv(ROOT/'MLP_nested_convergence.csv',index=False)
    cols=['Observed','Nested_MLP','Fixed_MLP','Climatology','RAW']; e=p.groupby('Year')[cols].mean().reset_index(); e['Model']='ENSEMBLE'; allp=pd.concat([p,e]); rows=[]
    for m,g in allp.groupby('Model'):
        base=np.abs(g.Climatology-g.Observed).mean()
        for method in cols[1:]:
            err=g[method]-g.Observed; mae=np.abs(err).mean(); rows.append((m,method,mae,np.sqrt(np.mean(err**2)),err.mean(),g[method].corr(g.Observed),1-mae/base))
    r=pd.DataFrame(rows,columns=['Model','Method','MAE','RMSE','Bias','r','MAE_skill']); r.to_csv(ROOT/'MLP_nested_metrics.csv',index=False); print(r.to_string(index=False)); print(p.groupby(['Architecture','Alpha','Activation']).size().sort_values(ascending=False).head(10))
if __name__=='__main__': main()
