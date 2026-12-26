#!/usr/bin/env python3
"""Circulation, indice pluviométrique, domaine de transfert et réponse linéaire."""
from validation import (np,pd,Path,ROOT,YEARS,P,MODELS,FEATURES,load_all,years_for,StandardScaler,
                        Ridge,argparse,ZipFile,TemporaryDirectory)
from controle_pluie import file_data,yds,from_may
from alternatives import season
from scipy.stats import wasserstein_distance
from datetime import datetime
import itertools
def correlation(a,b):
    a=a-a.mean(-1,keepdims=True);b=b-b.mean(-1,keepdims=True)
    return (a*b).sum(-1)/np.sqrt((a*a).sum(-1)*(b*b).sum(-1))
def main(out):
    def save(name,rows,cols):
        df=pd.DataFrame(rows,columns=cols.split())
        df.to_csv(out/(name+'.csv'),index=False);return df
    src=ROOT/'donnees'
    obs,inputs,raw,arch,*_=load_all(src);y=obs['NN']
    dates=pd.read_csv(out/'source_dates.csv')
    np.testing.assert_array_equal(y,dates[dates.model=='CHIRPS'].day_mean4)
    evaldata=pd.read_csv(ROOT/'annual_predictors_AMJ.csv')
    la={k:v.sort_values('Year')[FEATURES].to_numpy() for k,v in evaldata.groupby('Dataset')}
    xera=la['ERA5']
    wet=[];cycle=[];hist=[];timing=[];rawcorr=[];exposure=[];ridge=[];summary=[];ps=[];oldp=[];inventory=[]
    with TemporaryDirectory() as tmp,ZipFile(src/'indices_finals.zip') as ar,ZipFile(src/'tables.zip') as tb:
        for lib,z in [('indices',ar),('tables',tb)]:
            for file in sorted(z.namelist()):
                if file.endswith('.nc'):
                    vals,atts,ghist=file_data(z,file,Path(tmp))
                    sst=[k for k in vals if k.lower() in ['tos','sst','ts','sea_surface_temperature'] or 'sea_surface_temperature' in str(atts[k])]
                    inventory.append([lib,file,' '.join(vals),' '.join(sst)])
                    if lib=='tables' and 'ERA5' in file:
                        year,doy,cal=yds(vals,atts)
                        assert len(year)==17*91
                        np.testing.assert_array_equal(year,np.repeat(YEARS,91))
                        for yr in YEARS:
                            assert doy[year==yr][0]==datetime(int(yr),4,1).timetuple().tm_yday
                            assert np.all(np.diff(doy[year==yr])==1)
                        eram=np.column_stack([vals[k] for k in FEATURES]).reshape(17,91,7).mean(1)
                        np.testing.assert_allclose(xera,eram,atol=2e-6,rtol=0.)
        for (m,p),d in dates.groupby(['model','period']):
            fn='indices_finals/'+(m.lower()+'_std.nc' if m not in MODELS else m+'_'+p+'_indices.nc')
            x,atts,g=file_data(ar,fn,Path(tmp))
            year,doy,cal=yds(x,atts)
            d=d.sort_values('year')
            a=[from_may(x,year,doy,cal,yr)[1] for yr in d.year]
            n=min(map(len,a));a=np.stack([v[:n] for v in a])
            assert a.shape==((16,152) if m=='ERA5' else (len(years_for(p)),153))
            if m in MODELS:np.testing.assert_equal(raw[m,p],d.day_mean4.to_numpy())
            wet.append([m,p,len(a),a.mean(),a.std(),a[:,:5].mean(),(a[:,0]>0).sum(),a[:,:31].mean(),a[:,31:61].mean(),a[:,61:92].mean()])
            for i in range(n):cycle.append((m,p,i+1,a[:,i].mean(),(a[:,i]>0).mean()))
            # Calendar-aligned date, relative to 1 May assigned day 121 in all years.
            norm=d.day_mean4-d.first_available+121
            for key,datum in [('mean4',d.day_mean4),('calendar',norm),('fourpos',d.day_all4),
                ('twentypos',d.day_all20),('fourpentads',d.day_fourpentads)]:
                hist.append((m,p,key,len(d),datum.notna().sum(),datum.mean(),datum.std(),(datum<=125).sum(),
                     ((datum-(d.first_available if key!='calendar' else 121))<5).sum(),
                     (datum==(d.first_available if key!='calendar' else 121)).sum()))
            for yr,ar0 in zip(d.year,a):
                timing.append((m,p,yr,np.mean(ar0[:5]),np.mean(ar0[:31]),np.mean(ar0[31:61]),np.mean(ar0[61:92])))
    save('inventory',inventory,'Library File Variables SST')
    save('rain_index',wet,'Model Period N Mean SD May1_5 positive_on_May1 May June July')
    save('rain_cycle',cycle,'Model Period day_from_May1 meanI positive_fraction')
    save('rain_by_year',timing,'Model Period Year May1_5 May June July')
    rr=save('criteria',hist,'Model Period Rule N Found Mean SampleSD By125 May1to5 OnMay1')
    grp=rr[rr.Model.isin(MODELS)].copy()
    grp['sumdate']=grp.Mean*grp.Found
    tot=grp.groupby(['Rule','Period'])[['N','Found','sumdate','By125','May1to5','OnMay1']].sum()
    tot['Mean']=tot.sumdate/tot.Found
    for key in grp.Rule.unique():
        tot.loc[key,'Delta']=tot.loc[key,'Mean'].to_numpy()-tot.loc[(key,'hist'),'Mean']
    tot.to_csv(out/'rules_pooled.csv')
    for m in MODELS:
        a={p:season(inputs[m,p])[:,0,:] for p in P}
        np.testing.assert_allclose(a['eval'],la[m],rtol=0,atol=2e-6)
        tr=a['eval'];base=a['hist']
        s=StandardScaler().fit(tr);reg=Ridge(alpha=1).fit(s.transform(tr),y-y.mean())
        for p in P:
            v=a[p]
            outof=(v<tr.min(0))|(v>tr.max(0))
            exposure.append([m,p,len(v),outof.any(1).sum(),outof.sum(),*outof.sum(0)])
            for j,k in enumerate(FEATURES):
                col=v[:,j]
                at=tr[:,j]
                delta=(col.mean()-at.mean())/at.std()
                spread=col.std(ddof=1)/at.std(ddof=1)
                d=wasserstein_distance(at,col)/at.std()
                rawcorr.append([m,p,k,correlation(col,raw[m,p]),correlation(col,y) if p=='eval' else np.nan,
                    col.mean(),col.std(ddof=1),delta,spread,d,col.mean()-base[:,j].mean()])
                lag=correlation(col[1:],col[:-1]);yr=years_for(p);odd=yr%2==1
                ps.append([m,p,k,lag,col[odd].mean(),col[~odd].mean(),(np.sign(col[1:])!=np.sign(col[:-1])).sum(),col.min(),col.max()])
            if p not in P[:2]:
                d=s.transform(v).mean(0)-s.transform(base).mean(0)
                attr=reg.coef_*d
                delta=reg.predict(s.transform(v)).mean()-reg.predict(s.transform(base)).mean()
                np.testing.assert_allclose(attr.sum(),delta,atol=1.e-10)
                for k,coef,g,b in zip(FEATURES,reg.coef_,d,attr):ridge.append([m,p,k,coef,g,b])
                r=pd.read_csv(out/'alternatives_changes.csv')
                ref=r[(r.Model==m)&(r.Method=='Ridge')&(r.Mode=='annual')&(r.Period==p)&(r.Target=='NN')].delta
                np.testing.assert_allclose(delta,ref.to_numpy()[0],atol=1.e-9)
    save('coverage',exposure,'Model Period N AnyOutside TotalOutside '+' '.join(FEATURES))
    save('ridge_terms',ridge,'Model Period Predictor Coefficient Change_scaled Contribution')
    save('circulation',rawcorr,'Model Period Predictor r_RAW r_CHIRPS Mean SD Shift Ratio W1 Change_from_hist')
    save('sequences',ps,'Model Period Predictor r_lag Odd_mean Even_mean SignChanges Min Max')
    # Uncertainty of the correlation matrices. Common resampled year indices
    # for EVAL, ERA5 and CHIRPS. A descriptive interval for a single comparison.
    rng=np.random.default_rng(5405087)
    take=rng.integers(0,17,size=(10000,17))
    loo=np.stack([np.delete(np.arange(17),i) for i in range(17)])
    mats=[];targets=[];agreement=[]
    def pair(a,b):
        return [correlation(a,b),correlation(a[take],b[take]),correlation(a[loo],b[loo])]
    def form(q):return [q[0],*np.nanpercentile(q[1],[2.5,97.5]),np.nanmin(q[2]),np.nanmax(q[2])]
    def both(q,w):return form(q)+form([v-u for v,u in zip(q,w)])
    for m in ['ERA5']+MODELS:
        a=la[m]
        for j,k in enumerate(FEATURES):
            targets.append([m,k,*both(pair(a[:,j],y),pair(xera[:,j],y))])
            if m!='ERA5':
                agreement.append([m,k,xera[:,j].mean(),a[:,j].mean(),(a[:,j]-xera[:,j]).mean(),a[:,j].std()/xera[:,j].std(),*form(pair(a[:,j],xera[:,j]))])
            for i in range(j):
                mats.append([m,FEATURES[i],k,*both(pair(a[:,i],a[:,j]),pair(xera[:,i],xera[:,j]))])
    cols=' r p025 p975 minLOO maxLOO'
    add=cols+' diff_era diff025 diff975 diff_minLOO diff_maxLOO'
    save('matrix',mats,'Model X Y'+add)
    save('onset_corr',targets,'Model Predictor'+add)
    save('agreement',agreement,'Model Predictor ERA5 EVAL Bias SDRatio'+cols)
    print(tot.round(3).to_string())
    print('validated',len(inventory),'files, SST matches',sum(bool(r[-1]) for r in inventory))
if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--out',type=Path,default=ROOT/'nouveau_calcul')
    main(a.parse_args().out)

