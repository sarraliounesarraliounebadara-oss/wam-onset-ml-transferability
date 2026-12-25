#!/usr/bin/env python3
"""IJOC 5405087. Reconstitution indépendante du protocole journalier.
Les données sont déjà agrégées spatialement. Ce programme n'effectue ni choix de
graine en fonction des scores, ni calibrage de la prédiction sur les années test.
Il garde les sorties d'un témoin volontairement contaminé dans un champ à part.
Exécution : python3 validation.py --workers 6
"""
from pathlib import Path
import os
for lib in ['OMP','OPENBLAS','MKL','BLIS','NUMEXPR','VECLIB']:
    os.environ[lib+'_NUM_THREADS']='1'
from tempfile import TemporaryDirectory
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime,timedelta
from zipfile import ZipFile
from io import BytesIO
from importlib.metadata import version
import argparse, warnings, json, hashlib, sys, time
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Ridge
from netcdf_indices import read_nc

ROOT=Path(__file__).resolve().parent
MODELS=['CANRCM4','HIRHAM5','RACMO22T','RCA4']
P=['eval','hist','rcp45_2050','rcp85_2050','rcp45_2100','rcp85_2100']
YEARS=np.arange(1989,2006)
FEATURES=['AEJ','TEJ','AEW','WAM_u','WAM_v','Shear','GradT']
# Les quatre analyses sont fixées avant comparaison des erreurs.
EXPS={'AMJ_NN':(91,'NN'),'AMJ_BRUT':(91,'BRUT'),'AVRIL_NN':(30,'NN'),'MOY_AMJ_NN':(1,'NN')}
SEEDS=[0,1,2,3,4]
def required(ok,msg):
    if not ok: raise ValueError(msg)
def years_for(p):
    if p in P[:2]:return YEARS
    return np.arange(2036,2066) if p.endswith('2050') else np.arange(2071,2101)
def date_check(v,attr,years):
    unit,ref=attr['units'].split(' since ')
    base=datetime.fromisoformat(ref)
    cal=attr.get('calendar','standard')
    ds=[datetime(int(y),4,1)+timedelta(days=i) for y in years for i in range(91)]
    if cal in ['365_day','noleap']:
        def noon(date):
            return 365*date.year+(datetime(2001,date.month,date.day)-datetime(2001,1,1)).days
        delta=[noon(d)-noon(base) for d in ds]
    else:
        required(cal in ['gregorian','standard','proleptic_gregorian'],'Calendrier inattendu')
        delta=[(d-base).days for d in ds]
    frac=(base.hour*3600+base.minute*60+base.second)/86400
    np.testing.assert_array_equal(np.floor(v/{'days':1,'hours':24,'seconds':86400}[unit]+frac).astype(int),delta)
def get_series(z,file,years):
    df=pd.read_csv(BytesIO(z.read(file)),sep=r'\s+',index_col=0)
    np.testing.assert_array_equal(df.index.values,years)
    required(df.shape==(len(years),1) and np.isfinite(df.values).all(),file)
    return df.iloc[:,0].to_numpy(dtype=float)
def load_all(folder,include_future=True):
    ids=MODELS+['ENSEMBLE']; obs={};inputs={};raw={}
    periods=P if include_future else ['eval']
    ref=pd.read_csv(folder/'dates_reference.csv').set_index('Year')
    np.testing.assert_array_equal(ref.index.values,YEARS)
    obs['NN']=ref['NN'].to_numpy(dtype=float)
    obs['BRUT']=ref['BRUT'].to_numpy(dtype=float)
    with ZipFile(folder/'onset_brut.zip') as br:
        for m in ids:
            for p in periods:
                raw[m,p]=get_series(br,f'onset_brut/{m}/onset_brut_{p}.txt',years_for(p))
        for p in periods:
            np.testing.assert_allclose(raw['ENSEMBLE',p],np.mean([raw[m,p] for m in MODELS],axis=0),atol=1.e-10,rtol=0)
    with TemporaryDirectory() as tmp,ZipFile(folder/'tables.zip') as data:
        tmp=Path(tmp)/'current.nc'
        for m in MODELS:
            for p in periods:
                fn=f'tables/{m}/indices_{m}_{p}.nc'
                required(data.getinfo(fn).file_size<5_000_000,'NetCDF trop grand')
                tmp.write_bytes(data.read(fn))
                d,b,g=read_nc(tmp)
                yy=years_for(p)
                date_check(d['time'],b['time'],yy)
                x=np.column_stack([d[k] for k in FEATURES]).astype(np.float64)
                required(np.isfinite(x).all() and x.shape==(len(yy)*91,7),fn)
                inputs[m,p]=x.reshape(len(yy),91,7)
    # Les trois derniers elements restent vides. Ils gardent l'appel de imbrique.py, dont le texte entre dans la signature des lots enregistres.
    return obs,inputs,raw,{},{},{}
def fold(X,y,i):
    # i est l'indice de l'unique saison retirée. Le vecteur de test n'entre ni dans
    # l'ajustement de l'échelle ni dans les cibles de l'entraînement.
    keep=np.arange(len(y))!=i
    d=X.shape[1]
    train=X[keep].reshape(-1,len(FEATURES))
    vals=np.repeat(y[keep],d)
    center=vals.mean()
    scale=StandardScaler().fit(train)
    required(scale.n_samples_seen_==16*d and len(vals)==16*d,'Effectif incorrect')
    return scale,scale.transform(train),vals-center,center
def slice_x(X,d):
    return X.mean(1,keepdims=True) if d==1 else X[:,:d,:]
def one_fit(job):
    name,m,i,seed,X,y,target=job
    d=X.shape[1]
    sc,a,z,mu=fold(X,y,i)
    model=MLPRegressor(hidden_layer_sizes=(10,5),alpha=.5,solver='lbfgs',
                       activation='relu',max_iter=10000,max_fun=30000,random_state=seed)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always',ConvergenceWarning)
        model.fit(a,z)
    # La cible n'est vue que pour les 16 saisons de calibration. Chaque année
    # est prédite par tous les plis à seule fin de calculer le contrôle de fuite.
    pred=model.predict(sc.transform(X.reshape(-1,7))).reshape(17,d).mean(axis=1)+mu
    res=dict(experiment=name,model=m,heldout=YEARS[i],seed=seed,iterations=model.n_iter_,
             converged=not any(issubclass(q.category,ConvergenceWarning) for q in w),
             warning=' | '.join(str(q.message).split('\n')[0] for q in w),
             train_mean=mu,heldout_prediction=pred[i],loss=model.loss_)
    res.update({f'eval_{yr}':pred[j] for j,yr in enumerate(YEARS)})
    # Pour l'analyse principale, conserver en plus les 5 moyennes GCM par
    # réseau. Un même réseau fait les deux prédictions HIST et future.
    if target is not None:
        vals=model.predict(sc.transform(target.reshape(-1,7))).reshape(-1,d).mean(axis=1)+mu
        k=0
        for p in P[1:]:
            n=len(years_for(p));v=vals[k:k+n];k+=n
            res['mean_'+p]=v.mean()
            res['outside_'+p]=int(np.sum((v<121)|(v>366)))
        required(len(vals)==k,'Périodes incorrectes')
    return res
def start_worker(data):
    global block
    block=data
def run_one(key):
    name,m,i,seed=key
    x,y,fut=block[name,m]
    return one_fit((name,m,i,seed,x,y,fut))
def run(src,out,workers,experiments):
    out.mkdir(exist_ok=True,parents=True)
    t0=time.monotonic()
    obs,inputs,raw,*_=load_all(src)
    bundle={};registry=[];checks=[]
    for name in experiments:
        d,ref=EXPS[name];y=obs[ref]
        for m in MODELS:
            x=slice_x(inputs[m,'eval'],d)
            target=np.concatenate([inputs[m,p] for p in P[1:]]) if name=='AMJ_NN' else None
            bundle[name,m]=x,y,target
            for i,yr in enumerate(YEARS):
                sc,a,z,mu=fold(x,y,i)
                hold=sc.transform(x[i])
                ridge=Ridge(alpha=float(d)).fit(a,z).predict(hold).mean()+mu
                # Contrôle négatif. Modifier simultanément le bloc exclu et son
                # étiquette. Les objets servant à l'estimation doivent rester identiques.
                xm=x.copy();ym=y.copy();xm[i]+=5.*sc.scale_;ym[i]+=100.
                sc2,a2,z2,mu2=fold(xm,ym,i)
                for v,u in [(sc.mean_,sc2.mean_),(sc.scale_,sc2.scale_),(a,a2),(z,z2),(mu,mu2)]:
                    np.testing.assert_array_equal(v,u)
                checks.append([name,m,yr,','.join(str(v) for v in YEARS if v!=yr),16*d,d,mu,*sc.mean_,*sc.scale_,True])
                rw=raw[m,'eval']; b=np.arange(17)!=i
                registry.append([name,m,yr,y[i],mu,np.median(y[b]),rw[i],rw[i]+np.mean(y[b]-rw[b]),ridge])
    pd.DataFrame(registry,columns=['experiment','model','year','observed','climatology','median','raw','offset','ridge']).to_csv(out/'baselines.csv',index=False)
    pd.DataFrame(checks,columns=['experiment','model','heldout','train_years','n_train','n_heldout','target_center',*['mean_'+s for s in FEATURES],*['scale_'+s for s in FEATURES],'perturbation_ok']).to_csv(out/'folds.csv',index=False)
    manifest={'python':sys.version,'packages':{p:version(p) for p in ['numpy','scipy','pandas','scikit-learn','threadpoolctl']},
        'files':{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in list(src.glob('*.zip'))+[Path(__file__)]},
        'features':FEATURES,'years':YEARS.tolist(),'experiments':experiments,'seeds':SEEDS}
    (out/'run_info.json').write_text(json.dumps(manifest,indent=2))
    with ProcessPoolExecutor(max_workers=workers,initializer=start_worker,initargs=(bundle,)) as pool:
        for name in experiments:
            file=out/('fits_'+name+'.csv')
            keys=[(name,m,i,seed) for i in range(17) for m in MODELS for seed in SEEDS]
            fits=[]
            for row in pool.map(run_one,keys,chunksize=1):
                fits.append(row)
                if len(fits)%20==0:
                    pd.DataFrame(fits).to_csv(out/('progress_'+name+'.csv'),index=False)
                    print(name,len(fits),'/',len(keys),int(time.monotonic()-t0),'s',flush=True)
            data=pd.DataFrame(fits).sort_values(['model','heldout','seed'])
            required(len(data)==340 and data.heldout_prediction.notna().all(),'Données absentes')
            data.to_csv(file,index=False)
            (out/('progress_'+name+'.csv')).unlink(missing_ok=True)
            v=data.groupby(['model','heldout']).heldout_prediction.mean().unstack()
            ens=v.mean(0).to_numpy(); yy=obs[EXPS[name][1]]
            print(name,'ENSEMBLE MAE RMSE r',np.mean(abs(ens-yy)),np.sqrt(np.mean((ens-yy)**2)),np.corrcoef(ens,yy)[0,1],'convergence',data.converged.sum(),flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--source',type=Path,default=ROOT/'donnees')
    a.add_argument('--out',type=Path,default=ROOT/'nouveaux_resultats')
    a.add_argument('--workers',type=int,default=6)
    a.add_argument('--experiments',nargs='+',choices=list(EXPS),default=list(EXPS))
    args=a.parse_args()
    run(args.source,args.out,args.workers,args.experiments)

