#!/usr/bin/env python3
"""Extrapolation relative aux minima et maxima EVAL. Décomposition exacte
des arbres avec les mêmes conventions que pour le MLP. Dates RAW et seuil."""
from bilan import ROOT,Path,YEARS,P,MODELS,FEATURES,load_all,years_for,estimators,explain,np,pd,argparse,IDS
from alternatives import season
from controle_pluie import file_data,yds,rules,from_may
from validation import ZipFile,TemporaryDirectory

def main(out):
    def save(name,rows,cols):
        df=pd.DataFrame(rows,columns=cols.split())
        df.to_csv(out/(name+'.csv'),index=False);return df
    src=ROOT/'donnees'
    obs,inputs,raw,arch,*_=load_all(src);y=obs['NN']
    a=pd.read_csv(ROOT/'annual_predictors_AMJ.csv')
    old=pd.read_csv(out/'alternatives_seasons.csv')
    old=old[(old.Method=='ExtraTrees')&(old.Mode=='annual')&(old.Target=='NN')&(old.Model!='ENSEMBLE')]
    attr=[];exposure=[];sensitivity=[]
    for m in MODELS:
        x=a[a.Dataset==m].sort_values('Year')[FEATURES].to_numpy()
        for p in P:
            v=x if p=='eval' else season(inputs[m,p])[:,0,:]
            for i,(yr,z) in enumerate(zip(years_for(p),v,strict=True)):
                bg=x[IDS!=i] if p=='eval' else x
                low=bg.min(0);high=bg.max(0)
                indicator=(z<low)|(z>high)
                dev=np.maximum(0,(np.maximum(low-z,z-high)))/bg.std(0)
                exposure.append([m,p,yr,indicator.sum(),dev.max(),*dev.tolist()])
        for i in list(IDS)+[17]:
            tr=IDS!=i
            xx=x[tr] if i!=17 else season(inputs[m,'eval'])[:,0,:]
            ym=y[tr].mean()
            reg=estimators(1)['ExtraTrees'].fit(xx,y[tr]-ym)
            def f(a):return reg.predict(a)+ym
            for p in P[:1] if i<17 else P[1:]:
                v=x[[i]] if i<17 else season(inputs[m,p])[:,0,:]
                vals,base,sh=explain(f,xx,v)
                for yr,q,b,r in zip([YEARS[i]] if i<17 else years_for(p),vals,base,sh,strict=True):
                    attr.append((m,p,yr,q,b,*r,q-b-r.sum()))
        print(m,flush=True)
    b=save('extrapolation',exposure,'Model Period Year Nout MaxExcess '+' '.join(FEATURES))
    summary=[]
    for (m,p),g in pd.concat([b,b.assign(Model='POOLED')]).groupby(['Model','Period']):
        summary.append([m,p,len(g),*[(g.Nout>=i).sum() for i in [1,2,3,4]],g.Nout.mean(),g.MaxExcess.median(),g.MaxExcess.max(),*(g[FEATURES]>0).sum(0)])
    save('exposure_summary',summary,'Model Period N N1 N2 N3 N4 AvgOutside MedianMax Maximum '+' '.join(FEATURES))
    q=save('trees_shap',attr,'Model Period Year Estimate Base '+' '.join(FEATURES)+' Residual')
    check=q.merge(old,on=['Model','Period','Year'],validate='one_to_one')
    assert len(check)==616
    np.testing.assert_allclose(check.Estimate,check.Prediction,atol=1.e-9,rtol=0.)
    # Move the first eligible day to 1 June to quantify the influence of the
    # search window only. This exploratory perturbation is not used to fit ML.
    with TemporaryDirectory() as tmp,ZipFile(src/'indices_finals.zip') as ar:
        for m,p in [('CHIRPS','eval'),('ERA5','eval')]+[(m,p) for m in MODELS for p in P]:
            path='indices_finals/'+(m.lower()+'_std.nc' if m not in MODELS else m+'_'+p+'_indices.nc')
            x,aa,g=file_data(ar,path,Path(tmp));year,doy,cal=yds(x,aa)
            for yr in years_for(p):
                if m=='ERA5' and yr not in year:continue
                d,ii=from_may(x,year,doy,cal,yr)
                onset=rules(d,ii)['day_mean4']
                later=rules(d[31:],ii[31:])['day_mean4']
                sensitivity.append((m,p,yr,onset,later,later-onset))
    v=save('start_date',sensitivity,'Model Period Year May June Change')
    r=v[v.Model.isin(MODELS)].groupby('Period').agg(N=('May','size'),ValidJune=('June','count'),May=('May','mean'),June=('June','mean'))
    for k in ['May','June']:r['delta_'+k]=r[k]-r.at['hist',k]
    r.to_csv(out/'start_summary.csv')
    print(r.round(3).to_string())
if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--out',type=Path,default=ROOT/'nouveau_calcul')
    main(a.parse_args().out)

