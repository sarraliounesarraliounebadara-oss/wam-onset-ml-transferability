from pathlib import Path
import sys
import zipfile
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from scipy.stats import pearsonr
import warnings
from sklearn.exceptions import ConvergenceWarning
ROOT=Path(__file__).resolve().parent
features=['AEJ','TEJ','AEW','WAM_u','WAM_v','Shear','GradT']
models=['CANRCM4','HIRHAM5','RACMO22T','RCA4']
seeds=range(5)
a=pd.read_csv(ROOT.parent/'annual_predictors_AMJ.csv')
obs=pd.read_csv(ROOT/'dates_reference.csv').set_index('Year').BRUT.rename('Onset_DOY')
SORTIE=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT
rows=[]; seedrows=[]; warnings_count=0
for model in models:
    d=a[a.Dataset==model].set_index('Year').sort_index(); assert d.index.equals(obs.index)
    X=d[features].to_numpy(); y=obs.to_numpy(); assert np.isfinite(X).all() and len(y)==17
    for i,year in enumerate(d.index):
        train=np.arange(len(y))!=i
        scaler=StandardScaler().fit(X[train]); xt=scaler.transform(X[train]); xv=scaler.transform(X[[i]])
        # Center target using training data only; preserve target units and L2 penalty.
        mu=y[train].mean(); yt=y[train]-mu
        ridge=Ridge(alpha=1.0).fit(xt,yt).predict(xv)[0]+mu
        preds=[]
        for seed in seeds:
            net=MLPRegressor(hidden_layer_sizes=(10,5),alpha=.5,activation='relu',solver='lbfgs',max_iter=500,random_state=seed)
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter('always',ConvergenceWarning); net.fit(xt,yt)
            warnings_count+=sum(issubclass(v.category,ConvergenceWarning) for v in w)
            p=net.predict(xv)[0]+mu; preds.append(p); seedrows.append((model,year,seed,p))
        rows.append((model,year,y[i],mu,ridge,np.mean(preds),np.std(preds)))
    print(model,flush=True)
p=pd.DataFrame(rows,columns=['Model','Year','Observed','Climatology','Ridge','MLP','MLP_seed_SD'])
p.to_csv(SORTIE/'LOYO_predictions.csv',index=False)
pd.DataFrame(seedrows,columns=['Model','Year','Seed','Prediction']).to_csv(SORTIE/'LOYO_seed_predictions.csv',index=False)
e=p.groupby('Year')[['Observed','Climatology','Ridge','MLP']].mean().reset_index(); e['Model']='ENSEMBLE'; p=pd.concat([p,e],ignore_index=True)
metrics=[]
for m,g in p.groupby('Model'):
    y=g.Observed; base=mean_absolute_error(y,g.Climatology)
    for method in ['Climatology','Ridge','MLP']:
        v=g[method]; mae=mean_absolute_error(y,v); rmse=mean_squared_error(y,v)**.5
        metrics.append((m,method,mae,rmse,(v-y).mean(),pearsonr(y,v).statistic,1-mae/base))
r=pd.DataFrame(metrics,columns=['Model','Method','MAE','RMSE','Bias','r','MAE_skill']); r.to_csv(SORTIE/'LOYO_metrics.csv',index=False); print(r.round(3).to_string(index=False)); print('Convergence warnings:',warnings_count)
