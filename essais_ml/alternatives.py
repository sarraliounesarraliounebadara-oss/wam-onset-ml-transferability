#!/usr/bin/env python3
"""Reproduces the comparator settings, evaluates annual and daily input
strictly by year, and makes paired HIST and RCP predictions. All definitions
are fixed before the evaluation."""
from validation import (np,pd,Path,ROOT,YEARS,P,MODELS,FEATURES,load_all,years_for,StandardScaler,
                        Ridge,MLPRegressor,ConvergenceWarning,argparse,warnings)
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor,ExtraTreesRegressor,GradientBoostingRegressor
from sklearn.linear_model import ElasticNet
from io import BytesIO
from zipfile import ZipFile
from scipy.stats import pearsonr
import os,json,hashlib,time
def estimators(n):
    return {'Ridge':make_pipeline(StandardScaler(),Ridge(alpha=n)),
         'SVR':make_pipeline(StandardScaler(),SVR(C=10,epsilon=2,gamma='scale')),
         'RandomForest':RandomForestRegressor(n_estimators=100,min_samples_leaf=5*n,max_features=1.0,random_state=42,n_jobs=1),
         'ExtraTrees':ExtraTreesRegressor(n_estimators=100,min_samples_leaf=5*n,max_features=1.0,random_state=42,n_jobs=1),
         'GradientBoosting':GradientBoostingRegressor(n_estimators=50,max_depth=2,min_samples_leaf=3*n,learning_rate=.05,random_state=42),
         'ElasticNet':make_pipeline(StandardScaler(),ElasticNet(alpha=.5,l1_ratio=.5,tol=1.e-7,max_iter=50000))}
def season(data):
    # Averaging order of pandas groupby.
    return pd.DataFrame(data.reshape(-1,7)).groupby(np.repeat(np.arange(len(data)),data.shape[1])).mean().to_numpy()[:,None,:]
def base_row(ref,mode,m,key,p,values):
    return [(ref,mode,m,key,p,int(yr),float(v)) for yr,v in zip(years_for(p),values,strict=True)]
def method_for_one(outdir,m,ref,mode,obs,inputs,raw):
    first=ROOT/'donnees'
    name=outdir/(ref+'_'+m+'_'+mode+'.csv')
    if name.is_file():return
    y=obs[ref]; rows=[]; logs=[]
    d=1 if mode=='annual' else 91
    x={p:(season(inputs[m,p]) if d==1 else inputs[m,p]) for p in P}
    if d==1:
        a=pd.read_csv(ROOT/'annual_predictors_AMJ.csv')
        xx=a[a.Dataset==m].sort_values('Year')[FEATURES].to_numpy()[:,None,:]
        np.testing.assert_allclose(x['eval'],xx,atol=2e-6,rtol=0.)
    else:xx=x['eval']
    if mode=='annual' and ref=='BRUT':
        prev=pd.read_csv(first/'LOYO_seed_predictions.csv')
        vv=prev[prev.Model.eq(m)]
        assert vv.shape[0]==85 and vv.groupby('Year').Seed.nunique().eq(5).all()
        rows+=base_row(ref,mode,m,'MLP_previous','eval',vv.groupby('Year').Prediction.mean().loc[YEARS].to_numpy())
    if mode=='daily' or (mode=='annual' and ref=='NN'):
        ident='MOY_AMJ_NN' if d==1 else 'AMJ_'+ref
        prev=pd.read_csv(first/f'fits_{ident}.csv')
        vv=prev[prev.model.eq(m)]
        assert vv.shape[0]==85 and vv.groupby('heldout').seed.nunique().eq(5).all()
        for row in vv.itertuples():
            np.testing.assert_allclose(getattr(row,f'eval_{row.heldout}'),row.heldout_prediction,rtol=0,atol=0)
            np.testing.assert_allclose(y[YEARS!=row.heldout].mean(),row.train_mean,rtol=0,atol=1e-10)
        rows+=base_row(ref,mode,m,'MLP_previous','eval',vv.groupby('heldout').heldout_prediction.mean().loc[YEARS].to_numpy())
    for i,yr in enumerate(YEARS):
        tr=YEARS!=yr
        fit_x=xx[tr].reshape(-1,7)
        target=np.repeat(y[tr],d); mu=target.mean()
        assert len(target)==16*d and yr not in YEARS[tr]
        for k,reg in estimators(d).items():
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always',ConvergenceWarning)
                reg.fit(fit_x,target-mu)
            if any(issubclass(q.category,ConvergenceWarning) for q in caught):raise RuntimeError('Convergence '+k)
            v=reg.predict(xx[i]).mean()+mu
            rows.append((ref,mode,m,k,'eval',yr,v))
        if mode=='annual':
            c={'Climatology':mu,'Median':np.median(target),'RAW':raw[m,'eval'][i],
               'Offset':raw[m,'eval'][i]+(target-raw[m,'eval'][tr]).mean()}
            rows.extend((ref,mode,m,k,'eval',yr,q) for k,q in c.items())
    # One common 17-year EVAL training set after evaluation. No test on HIST or RCP.
    train=x['eval'].reshape(-1,7);Y=np.repeat(y,d)
    for k,reg in estimators(d).items():
        reg.fit(train,Y-Y.mean())
        for p in P[1:]:
            q=reg.predict(x[p].reshape(-1,7)).reshape(-1,d).mean(axis=1)+Y.mean()
            rows+=base_row(ref,mode,m,k,p,q)
    if mode=='annual':
        for p in P[1:]:
            rows+=base_row(ref,mode,m,'RAW',p,raw[m,p])
            rows+=base_row(ref,mode,m,'Offset',p,raw[m,p]+np.mean(y-raw[m,'hist']))
    df=pd.DataFrame(rows,columns=['Target','Mode','Model','Method','Period','Year','Prediction'])
    assert df.Prediction.notna().all()
    df.to_csv(name.with_suffix('.partial'),index=False);name.with_suffix('.partial').replace(name)
def ens(rows):
    df=pd.DataFrame(rows)
    idx=['Target','Mode','Method','Period','Year']
    assert not df.duplicated(idx+['Model']).any()
    assert df.groupby(idx).size().eq(4).all()
    e=df.groupby(idx).Prediction.mean().reset_index()
    e['Model']='ENSEMBLE'
    return pd.concat([df,e],ignore_index=True).sort_values(['Target','Mode','Method','Period','Model','Year'])
def statistics(annual,obs):
    details=[]; changes=[];hist=[]
    for (t,mode,m,k),q in annual.groupby(['Target','Mode','Model','Method']):
        y=obs[t]
        base=(y.sum()-y)/16
        b=abs(base-y)
        lookup={p:g.set_index('Year').Prediction.loc[years_for(p)].values for p,g in q.groupby('Period')}
        if 'eval' in lookup:
            v=lookup['eval'];e=v-y; mae=abs(e).mean()
            delta=abs(e)-b
            dr=(delta.sum()-delta)/16
            r=np.corrcoef(y,v)[0,1] if v.std()>1.e-9 and k not in ['Climatology','Median'] else np.nan
            details.append([t,mode,m,k,mae,np.sqrt(np.mean(e**2)),e.mean(),r,1-mae/b.mean(),v.std()/y.std(),
                            int((delta< -1.e-10).sum()),int((abs(delta)<1.e-10).sum()),dr.min(),dr.max(),dr[1]])
        if 'hist' in lookup:
            q0=lookup['hist'];h=q0.mean()
            hist.append([t,mode,m,k,h,h-y.mean(),q0.std(ddof=1),q0.std()/y.std(),q0.min(),q0.max()])
            for p in P[2:]:
                v=lookup[p]
                changes.append([t,mode,m,k,p,h,v.mean(),v.mean()-h,v.std(ddof=1),v.min(),v.max()])
    return (pd.DataFrame(details,columns=['Target','Mode','Model','Method','MAE','RMSE','Bias','r','MAE_skill','SD_ratio','wins','ties','min_gap_drop_one','max_gap_drop_one','gap_drop_1990']),
            pd.DataFrame(hist,columns=['Target','Mode','Model','Method','HIST_mean','mean_bias','HIST_sample_sd','SD_ratio','min','max']),
            pd.DataFrame(changes,columns=['Target','Mode','Model','Method','Period','hist','future','delta','future_sample_sd','min','max']))
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=ROOT/'nouveau_calcul')
    args=parser.parse_args();out=args.out;d=out/'alternatives';d.mkdir(parents=True,exist_ok=True)
    obs,inputs,raw,*_=load_all(ROOT/'donnees')
    now=time.monotonic()
    for ref,mode in [('BRUT','annual'),('NN','annual'),('BRUT','daily'),('NN','daily')]:
        for m in MODELS:
            method_for_one(d,m,ref,mode,obs,inputs,raw)
            print(ref,mode,m,int(time.monotonic()-now),'s',flush=True)
    data=ens(pd.concat([pd.read_csv(x) for x in sorted(d.glob('*.csv'))],ignore_index=True))
    data.to_csv(out/'alternatives_seasons.csv',index=False)
    scores,hist,projs=statistics(data,obs)
    scores.to_csv(out/'alternatives_metrics.csv',index=False)
    hist.to_csv(out/'alternatives_hist.csv',index=False)
    projs.to_csv(out/'alternatives_changes.csv',index=False)
    print(scores[(scores.Target=='BRUT')&(scores.Model=='ENSEMBLE')].round(4).to_string(index=False))
if __name__=='__main__':main()
