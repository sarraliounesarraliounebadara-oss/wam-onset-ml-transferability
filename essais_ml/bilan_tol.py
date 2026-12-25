#!/usr/bin/env python3
"""Sélection strictement interne, validation externe, transferts et Shapley
interventionnel exact sur les sept variables. Aucune sélection de graine."""
import imbrique as ref
from imbrique import (np,pd,IDS,MODELS,FEATURES,GRID,SPLITS,SEEDS,ROOT,Path,YEARS,
    warnings,ConvergenceWarning,StandardScaler,MLPRegressor,load_all,argparse)
from alternatives import statistics,base_row,ens,years_for,P,estimators
from math import comb
from itertools import product

def read_grid(out,m,t):
    pack=[]
    for c in range(len(GRID)):
        with np.load(out/'lots'/f'{t}_{m}_{c:02d}.npz') as f:
            assert f['config']==c and f['model']==m and f['ref']==t and f['sig']==ref.cache[m,t][1]
            pack.append([f[k] for k in ['p','extended','warning','iterations']])
    return [np.stack(s) for s in zip(*pack)]
def select(all_preds,y):
    # Each fit excludes both i (outer) and j (inner). In the outer fold i
    # only column j's target is compared with the inner predictions.
    q=all_preds.mean(axis=2)
    inner=np.full((50,17,17),np.nan)
    for k,(i,j) in enumerate(SPLITS[:136]):
        inner[:,i,j]=q[:,k,1];inner[:,j,i]=q[:,k,0]
    loss=np.stack([np.mean(np.abs(inner[:,i,IDS!=i]-y[IDS!=i]),axis=1) for i in IDS],axis=1)
    assert np.isfinite(loss).all()
    oof=q[:,136:,0]
    full_loss=abs(oof-y).mean(1)
    choice=loss.argmin(0)
    return loss,oof,choice,full_loss
def network(x,y,c):
    scal=StandardScaler().fit(x)
    mu=y.mean();sd=y.std() or 1
    z=(y-mu)/sd
    models=[];flags=[]
    a,al,act=GRID[c]
    for s in SEEDS:
        net=MLPRegressor(hidden_layer_sizes=a,alpha=al,activation=act,solver='lbfgs',
                         tol=.001,max_iter=2000,random_state=s)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always',ConvergenceWarning)
            net.fit(scal.transform(x),z)
        flags.append((s,net.n_iter_,any(issubclass(w.category,ConvergenceWarning) for w in caught)))
        models.append(net)
    def predict(X,byseed=False):
        v=scal.transform(X)
        pred=np.column_stack([net.predict(v)*sd+mu for net in models])
        return pred if byseed else pred.mean(axis=1)
    return predict,flags
def explain(f,bg,test):
    masks=(np.arange(128)[:,None]>>np.arange(7))%2==1
    phi=np.zeros((len(test),7))
    hybrid=np.where(masks[None,:,None,:],test[:,None,None,:],bg[None,None,:,:])
    val=f(hybrid.reshape(-1,7)).reshape(len(test),128,len(bg)).mean(2)
    for j in range(7):
        idx=np.flatnonzero(~masks[:,j])
        weight=np.array([1/(7*comb(6,int(a))) for a in masks[idx].sum(1)])
        phi[:,j]=(val[:,idx+2**j]-val[:,idx])@weight
    estimate=f(test)
    np.testing.assert_allclose(estimate,val[:,-1],atol=1.e-8,rtol=0.)
    np.testing.assert_allclose(estimate,val[:,0]+phi.sum(1),atol=1.e-8,rtol=0.)
    return estimate,val[:,0],phi

def run(out,refs):
    obs,inputs,raw,arch,spread,logs=load_all(ROOT/'donnees')
    data=ref.sources();ref.prepare(data)
    scores=[];runs=[];final=[];report=[];rec=[];hold=[];rows=[];tests=[];attr=[];recfit=[]
    for t,m in product(refs,MODELS):
        x,y=data[m,t]
        annual={p:inputs[m,p].mean(1) for p in P[1:]}
        pp,ex,w,it=read_grid(out,m,t)
        for v,(label,pr) in enumerate([('100',pp),('2000',ex)]):
            loss,outer,sel,full=select(pr,y)
            best=int(full.argmin())
            for c,(a,l,fn) in enumerate(GRID):
                report.append((t,m,label,c,str(a),l,fn,w[c,:136,:,v].sum(),w[c,136:,:,v].sum(),
                    it[c,:,:,v].max(),np.sum(sel==c),full[c],c==best))
                for i in IDS:
                    scores.append((t,m,label,YEARS[i],c,str(a),l,fn,loss[c,i],sel[i]==c,outer[c,i]))
            final.append((t,m,label,best,*GRID[best],full[best]))
            for i,c in enumerate(sel):
                rec.append((t,m,label,YEARS[i],c,*GRID[c],loss[c,i],y[i],outer[c,i],outer[2,i],
                    *pr[c,136+i,:,0],w[c,136+i,:,v].sum()))
            suffix='_100' if v==0 else ''
            rows+=base_row(t,'annual',m,'Nested_MLP'+suffix,'eval',outer[sel,IDS])
            rows+=base_row(t,'annual',m,'Fixed_MLP'+suffix,'eval',outer[2])
            if v==0:continue
            for k,sub in [('shallow',np.arange(10,50)),('10_5',np.arange(10)),
                        ('5',np.arange(10,20)),('3',np.arange(20,30)),('2',np.arange(30,40)),('1',np.arange(40,50))]:
                subs=sub[loss[sub].argmin(0)]
                rows+=base_row(t,'annual',m,'Width_'+k,'eval',outer[subs,IDS])
        # Perturb the outer response for the selector alone. Training matrices
        # are immutable. Test each held-out refit with standard scikit-learn.
        for i in list(IDS)+[17]:
            tr=IDS!=i
            c=sel[i] if i<17 else best
            pred,flags=network(x[tr],y[tr],c)
            yr=YEARS[i] if i<17 else 'full'
            for s,its,fail in flags:recfit.append((t,m,yr,c,s,its,fail))
            if i<17:
                yy=y.copy();yy[i]+=500
                assert select(ex,yy)[2][i]==c
                diff=abs(pred(x[[i]],True)[0]-ex[c,136+i,:,0])
                tests.append((t,m,yr,c,diff.max(),*flags[0][1:],*flags[1][1:]))
                (print("ECART reajustement-lots",t,m,yr,c,diff.max(),flush=True) if diff.max()>1e-8 else None)
            vals={p:pred(a) for p,a in annual.items()}
            for p in P[2:]:hold.append((t,m,yr,c,p,vals[p].mean()-vals['hist'].mean()))
            if i==17:
                for p,u in vals.items():rows+=base_row(t,'annual',m,'Nested_MLP',p,u)
            if t=='NN':
                # One held-out case per outer fold. For HIST/RCP use one fixed
                # reference distribution of all 17 EVAL seasons.
                for p,test in ({'eval':x[[i]]} if i<17 else annual).items():
                    ylist=[yr] if p=='eval' else years_for(p)
                    pr,base,sh=explain(pred,x[tr],test)
                    for year,q,b,r in zip(ylist,pr,base,sh,strict=True):
                        attr.append((m,p,year,c,q,b,*r,q-b-r.sum()))
        print(t,m,'full fit',GRID[best],'max selected error',max(r[4] for r in tests),flush=True)
    def save(name,values,cols):
        tab=pd.DataFrame(values,columns=cols.split())
        tab.to_csv(out/(name+'.csv'),index=False);return tab
    save('inner',scores,'Target Model Limit Year Config Architecture Alpha Activation InnerMAE Selected Heldout_for_audit')
    save('convergence',report,'Target Model Limit Config Architecture Alpha Activation InnerWarnings OuterWarnings MaxIter SelectedN FullCV_MAE SelectedFull')
    save('full',final,'Target Model Limit Config Architecture Alpha Activation CV_MAE_selection_only')
    save('selection',rec,'Target Model Limit Year Config Architecture Alpha Activation InnerMAE Observed HeldOut Fixed Seed0 Seed1 Warnings')
    save('check_sklearn',tests,'Target Model Year Config MaxError N0 W0 N1 W1')
    save('refit_log',recfit,'Target Model Excluded Config Seed Iterations Warning')
    save('training_sensitivity',hold,'Target Model Excluded Config Period Delta')
    if attr:
        a=save('shap',attr,'Model Period Year Config Estimate Base '+' '.join(FEATURES)+' Residual')
        means=a.groupby(['Model','Period'])[FEATURES].mean()
        u=means.copy()
        for m in MODELS:
            for p in P[1:]:u.loc[(m,p),:]=means.loc[(m,p)]-means.loc[(m,'hist')]
            u.loc[(m,'eval'),:]=np.nan
        mag=a.groupby(['Model','Period'])[FEATURES].agg(lambda v:abs(v).mean())
        pd.concat([means.add_prefix('signed_'),mag.add_prefix('absolute_'),u.add_prefix('difference_')],axis=1).to_csv(out/'shap_summary.csv')
    old=pd.read_csv(out/'alternatives_seasons.csv')
    old=old[old.Target.isin(refs)]
    merged=ens(pd.concat([old[old.Model!='ENSEMBLE'],pd.DataFrame(rows,columns=['Target','Mode','Model','Method','Period','Year','Prediction'])]))
    merged.to_csv(out/'predictions.csv',index=False)
    sc,hi,de=statistics(merged,obs)
    for name,obj in [('metrics',sc),('historical',hi),('changes',de)]:obj.to_csv(out/(name+'.csv'),index=False)
    print(sc[(sc.Target==refs[0])&(sc.Model=='ENSEMBLE')].round(4).to_string(index=False))
    if attr:
        diag=a.merge(merged.query("Method=='Nested_MLP' and Target=='NN'"),on=['Model','Period','Year'],validate='one_to_one')
        ee=(diag.Estimate-diag.Prediction).abs(); print("ECART estimation SHAP - prediction des lots : %d valeurs sur %d au-dessus de 1e-8, max %.4f j" % (int((ee>1e-8).sum()),len(ee),ee.max()),flush=True)
        assert len(diag)==616
        for r in de.query("Method=='Nested_MLP' and Target=='NN' and Model!='ENSEMBLE'").itertuples():
            np.testing.assert_allclose(u.loc[(r.Model,r.Period),:].sum(),r.delta,atol=1.e-8,rtol=0)
if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--out',type=Path,default=ROOT/'nouveau_calcul')
    a.add_argument('--targets',nargs='+',choices=['NN','BRUT'],default=['NN','BRUT'])
    args=a.parse_args();run(args.out,args.targets)

