#!/usr/bin/env python3
"""Internal transport check. Fit a two-predictor ordinary least squares relation
to each RCM's own EVAL rainfall dates. Evaluate it within the same simulation
system in HIST, without aligning a GCM year with CHIRPS. No refit on HIST.
Run after controle_pluie.py. The main statistical target is not changed.
"""
from validation import (np,pd,Path,ROOT,YEARS,P,MODELS,FEATURES,load_all,years_for,StandardScaler,argparse)
from alternatives import season
from sklearn.linear_model import LinearRegression

def fitpredict(x,y,xout):
    # The year left out, where applicable, is absent from both x and y.
    scale=StandardScaler().fit(x)
    a=scale.transform(x)
    b=scale.transform(xout)
    model=LinearRegression().fit(a,y)
    pred=model.predict(b)
    # Independent least-squares check in physical units, intercept included.
    design=np.column_stack((np.ones(len(y)),x))
    coef,_,rank,_=np.linalg.lstsq(design,y,rcond=None)
    assert rank==3
    np.testing.assert_allclose(pred,coef[0]+xout@coef[1:],rtol=0,atol=1.e-9)
    return pred,coef,model.coef_,np.linalg.cond(a)

def check(out):
    _,inputs,raw,*_=load_all(ROOT/'donnees')
    features=['WAM_u','GradT']
    indices=[list(FEATURES).index(i) for i in features]
    dates=pd.read_csv(out/'source_dates.csv')
    annual=[]; summaries=[]; fits=[]; changes=[]
    for m in MODELS:
        x={p:season(inputs[m,p])[:,0,indices] for p in P}
        first={}
        y={p:np.asarray(raw[m,p],float) for p in P}
        for p in P:
            z=dates.query('model==@m and period==@p').sort_values('year')
            np.testing.assert_array_equal(years_for(p),z.year)
            first[p]=z.first_available.to_numpy(dtype=float)
            assert np.isin(first[p],[121,122]).all()
            np.testing.assert_array_equal(y[p],z.day_mean4)
            assert x[p].shape==(len(y[p]),2)
            assert np.isfinite(x[p]).all() and np.isfinite(y[p]).all()
        ev=x['eval'];t=y['eval'];n=len(t)
        assert n==17
        loo=[];base=[];ids=np.arange(n)
        for i in ids:
            keep=ids!=i
            yh,*_=fitpredict(ev[keep],t[keep],ev[[i]])
            loo.append(yh[0]);base.append(t[keep].mean())
        # One frozen EVAL relation for all GCM-driven experiments.
        order=[p for p in P if p!='eval']
        preds,b,bs,cn=fitpredict(ev,t,np.vstack([x[p]for p in order]))
        fits.append([m,*b,*bs,cn])
        hat={'eval':np.array(loo)}
        ref={'eval':np.array(base)}
        j=0
        for p in order:
            k=j+len(y[p])
            hat[p]=preds[j:k];ref[p]=np.full(len(y[p]),t.mean())
            j=k
        assert j==len(preds)
        for p in P:
            yr=years_for(p);obs=y[p];est=hat[p];benchmark=ref[p]
            # 1 May to 27 September inclusive (the last window of four running pentads starts on day 150).
            bounded=np.clip(est,first[p],first[p]+149)
            for i,a in enumerate(yr):
                annual.append([m,p,int(a),*x[p][i],obs[i],est[i],benchmark[i],first[p][i],bounded[i]])
            err=est-obs
            mae=np.mean(abs(err))
            rms=np.mean(err**2)**.5
            rmsb=np.mean((benchmark-obs)**2)**.5
            maeb=np.mean(abs(benchmark-obs))
            crmse=np.std(err,ddof=0)
            np.testing.assert_allclose(rms**2,err.mean()**2+crmse**2)
            # Retrospective anomaly comparison with zero predicted anomaly.
            # Uses each period's means only for scoring, never for fitting.
            crmseb=np.std(obs,ddof=0)
            summaries.append([m,p,obs.mean(),est.mean(),err.mean(),mae,maeb,1-mae/maeb,
                              rms,rmsb,np.corrcoef(obs,est)[0,1],crmse,crmseb,
                              1-crmse/crmseb,np.sum(est!=bounded),np.mean(abs(bounded-obs)),np.std(bounded-obs,ddof=0)])
            if p not in ['eval','hist']:
                dx=x[p].mean(axis=0)-x['hist'].mean(axis=0)
                c=b[1:]*dx
                delta=np.mean(est)-np.mean(hat['hist'])
                np.testing.assert_allclose(delta,c.sum(),rtol=0,atol=1e-9)
                changes.append([m,p,obs.mean()-y['hist'].mean(),delta,*c])
    for name,r,h in [
        ('internal_fit',fits,'Model Intercept bU bGradT bU_EVAL_SD bGradT_EVAL_SD Condition'),
        ('internal_dates',annual,'Model Period Year U GradT Own_RAW OLS EvalMean First Bounded'),
        ('internal_test',summaries,'Model Period RawMean EstMean Bias MAE MAE_base Skill RMSE RMSE_base r cRMSE cRMSE_zero cSkill Outside MAE_bounded cRMSE_bounded'),
        ('internal_changes',changes,'Model Period Own_RAW OLS U_term GradT_term')]:
        d=pd.DataFrame(r,columns=h.split())
        d.to_csv(out/(name+'.csv'),index=False)
        if name=='internal_test':print(d.query('Period in ["eval","hist"]').round(3).to_string(index=False))
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=ROOT/'nouveau_calcul')
    check(parser.parse_args().out)

