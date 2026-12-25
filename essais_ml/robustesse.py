#!/usr/bin/env python3
"""Qualification des résultats. Aucune exclusion de RCM dans l'analyse principale."""
from bilan import (ROOT,Path,YEARS,P,MODELS,FEATURES,load_all,years_for,np,pd,argparse,IDS,GRID,SPLITS,select,read_grid,ref)
def main(out):
    def save(name,rows,cols):
        df=pd.DataFrame(rows,columns=cols.split())
        df.to_csv(out/(name+'.csv'),index=False);return df
    def df(f):return pd.read_csv(out/(f+'.csv'))
    obs,x,raw,arch,*_=load_all(ROOT/'donnees')
    data=ref.sources();ref.prepare(data);y=obs['NN']
    conv=[];stab=[];delta=[];sensitivity=[];training=[];wsel=[];summary=[]
    g=df('predictions').query("Target=='NN' and Period=='eval' and Mode=='annual'")
    for m in MODELS:
        pp,pr,w,it=read_grid(out,m,'NN')
        loss,oof,sel,full=select(pr,y)
        flags=np.zeros((50,17),dtype=int)
        for k,(i,j) in enumerate(SPLITS[:136]):
            val=w[:,k,:,1].sum(1)
            flags[:,i]+=val;flags[:,j]+=val
        rejected=np.where(flags>0,np.inf,loss)
        filtered=rejected.argmin(0)
        for i in IDS:
            s=sel[i];c=filtered[i]
            conv.append([m,YEARS[i],s,c,int(s!=c),flags[s,i],w[c,i+136,:,1].sum(),
                    oof[s,i],oof[c,i],y[i]])
        assert np.isfinite(np.min(rejected,0)).all()
        wsel.append([m,int(w[:,:136,:,1].sum()),int(w[:,136:,:,1].sum()),
                      int((sel!=filtered).sum()),int(flags[sel,IDS].sum()),int(w[sel,136+IDS,:,1].sum())])
    save('warning_summary',wsel,'Model FlagInner FlagOuter Reselections InnerFlagsSelected OuterFlagsSelected')
    cv=save('warning_screen',conv,'Model Year Selected Filtered Changed InnerFlagSelected OuterFlagFiltered Heldout FilteredPrediction Observed')
    ens=cv.groupby('Year').FilteredPrediction.mean().to_numpy()
    print('screen',sum(cv.Changed),np.mean(abs(ens-y)),np.sqrt(np.mean((ens-y)**2)),flush=True)
    daily0=pd.read_csv(ROOT/'donnees'/'fits_AMJ_NN.csv')
    for test in ['AMJ_NN','MOY_AMJ_NN','AVRIL_NN','AMJ_BRUT']:
        a=pd.read_csv(ROOT/'donnees'/('fits_'+test+'.csv'))
        target=obs['BRUT'] if test.endswith('BRUT') else y
        assert a.groupby(['model','heldout']).size().eq(5).all()
        for m in MODELS+['ENSEMBLE']:
            z=a if m=='ENSEMBLE' else a[a.model==m]
            pred=z.groupby('heldout').heldout_prediction.mean().loc[YEARS].to_numpy()
            baseline=(target.sum()-target)/16
            e=pred-target
            summary.append([test,m,len(z),sum(~z.converged),np.mean(abs(e)),np.sqrt(np.mean(e**2)),e.mean(),np.corrcoef(pred,target)[0,1],1-np.mean(abs(e))/np.mean(abs(baseline-target))])
    save('initial_mlp',summary,'Experiment Model Fits Warnings MAE RMSE Bias Pearson MAEskill')
    d=df('changes').query("Target=='NN' and Mode=='annual' and Model!='ENSEMBLE'")
    z=df('training_sensitivity').query("Target=='NN' and Excluded!='full'")
    # With DATE/seed fixed, a single training subsample for each period.
    for p in P[2:]:
        for m in MODELS+['ENSEMBLE']:
            chunk=z[z.Period==p] if m=='ENSEMBLE' else z[(z.Period==p)&(z.Model==m)]
            changes=chunk.groupby('Excluded').Delta.mean()
            q=daily0.copy() if m=='ENSEMBLE' else daily0[daily0.model==m].copy()
            avg=(q['mean_'+p]-q.mean_hist).groupby(q.heldout).mean()
            assert len(avg)==len(changes)==17
            for k,v in [('daily_fixed',avg),('annual_nested',changes)]:
                training.append([m,k,p,v.mean(),v.min(),v.median(),v.max(),(abs(v)<.01).sum()])
        for method,sub in d[d.Period==p].groupby('Method'):
            for omit in MODELS+['none']:
                u=sub[sub.Model!=omit].delta
                delta.append([p,method,omit,u.mean(),u.min(),u.max()])
    save('omit_model',delta,'Period Method Omitted Mean Min Max')
    save('omit_year',training,'Model Method Period Mean Min Median Max Within001')
    # Fixed out-of-fold predictions. Omission is a leverage check only.
    for m in MODELS+['ENSEMBLE']:
        tab=g[g.Model==m].pivot(index='Year',columns='Method',values='Prediction')
        for k in ['RAW','Nested_MLP','ExtraTrees','Ridge','Fixed_MLP','Width_10_5','MLP_previous','Offset']:
            p=tab[k].to_numpy();base=tab.Climatology.to_numpy()
            ae=abs(p-y)-abs(base-y)
            inc=p-base
            for i in IDS:
                sensitivity.append([m,k,YEARS[i],p[i],y[i],base[i],ae[i],inc[i],np.mean(ae[IDS!=i])])
            stab.append([m,k,np.mean(abs(inc)),np.max(abs(inc)),(abs(inc)<.01).sum(),
                np.corrcoef(inc,y-base)[0,1],np.mean(ae),np.min((ae.sum()-ae)/16),np.max((ae.sum()-ae)/16)])
    save('skill_by_year',sensitivity,'Model Method Year Prediction CHIRPS Baseline AEgap Increment MeanGapWithoutYear')
    save('skill_leverage',stab,'Model Method MAinc MaxInc NearMean r_inc AEgap MinDrop MaxDrop')
    # Frozen empirical backgrounds. No ranking of near-zero contributions.
    for k in ['shap','trees_shap']:
        a=df(k)
        assert len(a)==616 and a.Residual.abs().max()<1.e-8
        rows=[]
        for m in MODELS:
            for p in P:
                u=a[(a.Model==m)&(a.Period==p)]
                h=a[(a.Model==m)&(a.Period=='hist')]
                assert len(u)==len(years_for(p))
                for j in FEATURES:
                    v=u[j]
                    rows.append([m,p,j,v.abs().mean(),v.mean(),v.mean()-h[j].mean() if p!='eval' else np.nan,
                                  v.abs().max(),(v.abs().sum()-v.abs().max())/(len(v)-1)])
                if p in P[2:]:
                    expected=u.Estimate.mean()-h.Estimate.mean()
                    diff=(u[FEATURES].mean()-h[FEATURES].mean()).sum()
                    assert abs(expected-diff)<1.e-8
        save(k+'_audit',rows,'Model Period Predictor MeanAbs Signed Delta MaxAbs MeanAbsWithoutPeak')
    # Check every reported aggregate by reconstruction from the individual seasons.
    season=df('predictions');meta=df('metrics');proj=df('changes')
    assert not season.duplicated(['Target','Mode','Model','Method','Period','Year']).any()
    assert np.isfinite(season.Prediction).all()
    key=['Target','Mode','Model','Method']
    sea=season.pivot(index=key+['Period'],columns='Year',values='Prediction')
    for q in meta.itertuples():
        y0=obs[q.Target];a=sea.loc[(q.Target,q.Mode,q.Model,q.Method,'eval'),YEARS].to_numpy()
        dd=a-y0
        np.testing.assert_allclose([q.MAE,q.RMSE,q.Bias,q.MAE_skill],
            [np.mean(abs(dd)),np.linalg.norm(dd)/np.sqrt(17),dd.mean(),1-abs(dd).sum()/abs(y0-(y0.sum()-y0)/16).sum()],atol=1.e-9,rtol=0.)
    for q in proj.itertuples():
        i=(q.Target,q.Mode,q.Model,q.Method)
        delta=sea.loc[i+(q.Period,)].dropna().mean()-sea.loc[i+('hist',)].dropna().mean()
        assert abs(delta-q.delta)<1.e-8
    print('Verified',len(meta),'score rows and',len(proj),'future changes.',flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--out',type=Path,default=ROOT/'nouveau_calcul')
    main(a.parse_args().out)

