#!/usr/bin/env python3
"""LOYO imbriquée IJOC. Une sauvegarde atomique par modèle, cible et configuration.
Reprise automatique. Deux graines fixes, 136 paires uniques pour 272 validations
internes, 17 prédictions externes par configuration afin de rendre l'audit possible.
Le test externe n'est jamais consulté pour la sélection.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
from test_mlp_nested import GRID,MODELS,SEEDS,FEATURES,ROOT
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import warnings,argparse,time,hashlib,itertools,json,sys
import numpy as np,pandas as pd,sklearn,scipy
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from validation import load_all,YEARS
IDS=np.arange(17)
SPLITS=list(itertools.combinations(range(17),2))+[(i,) for i in range(17)]
def sources():
    obs,inputs,raw,_,_,_=load_all(ROOT/'donnees',False)
    a=pd.read_csv(ROOT/'annual_predictors_AMJ.csv')
    b=pd.read_csv(ROOT/'RAW_onset_annual.csv')
    source={}
    for m in MODELS:
        u=a[a.Dataset==m].sort_values('Year')
        v=b[(b.Period=='eval')&(b.Model==m)].sort_values('Year')
        for h in [u,v]:np.testing.assert_array_equal(h.Year,YEARS)
        np.testing.assert_array_equal(v.CHIRPS,obs['BRUT'])
        np.testing.assert_allclose(v.RAW,raw[m,'eval'],rtol=0,atol=1.e-10)
        x=u[FEATURES].to_numpy(dtype=float)
        if not (np.isfinite(x).all() and x.shape==(17,7)):raise ValueError(m)
        print(m,'maximal annual difference between csv and tables',np.max(abs(x-inputs[m,'eval'].mean(1))),flush=True)
        np.testing.assert_allclose(x,inputs[m,'eval'].mean(1),rtol=1.e-5,atol=1.e-6)
        for ref,y in obs.items():
            source[m,ref]=(x,y)
    return source

def prepare(data):
    global cache
    sklearn.set_config(assume_finite=True)
    cache={}
    for (m,ref),(x,y) in data.items():
        folds=[]
        for test in SPLITS:
            tr=IDS[~np.isin(IDS,test)]
            te=np.array(test)
            assert not set(tr)&set(te)
            s=StandardScaler().fit(x[tr])
            mu=y[tr].mean();sd=y[tr].std() or 1.
            folds.append((s.transform(x[tr]),(y[tr]-mu)/sd,s.transform(x[te]),mu,sd))
        sig=hashlib.sha256(x.tobytes()+y.tobytes()+str((GRID,SEEDS,sklearn.__version__,scipy.__version__,np.__version__)).encode()+Path(__file__).read_bytes()).hexdigest()
        cache[m,ref]=folds,sig

def fit(a,z,b,mu,sd,c,seed,limit):
    arch,alpha,act=GRID[c]
    model=MLPRegressor(hidden_layer_sizes=arch,alpha=alpha,activation=act,solver='lbfgs',
                       tol=.001,max_iter=limit,random_state=seed)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always',ConvergenceWarning)
        model.fit(a,z)
    flag=any(issubclass(q.category,ConvergenceWarning) for q in w)
    return model.predict(b)*sd+mu,model.n_iter_,flag
def single(job):
    m,ref,c,out=job
    folds,sig=cache[m,ref]
    path=out/f'{ref}_{m}_{c:02d}.npz'
    if path.exists():
        with np.load(path,allow_pickle=False) as save:
            if save['sig'].item()==sig and save['p'].shape==(153,2,2):
                return m,ref,c,'reused'
        raise ValueError(f'Provenance changée ou point de reprise invalide : {path}')
    p=np.full((153,2,2),np.nan);fixed=p.copy()
    iterations=np.zeros((153,2,2),dtype=np.int32);flag=np.zeros_like(iterations,dtype=bool)
    for k,data in enumerate(folds):
        for j,seed in enumerate(SEEDS):
            r,it,w=fit(*data,c,seed,100)
            p[k,j,:len(r)]=r
            iterations[k,j,0]=it;flag[k,j,0]=w
            if w:
                r,it,w=fit(*data,c,seed,2000)
            fixed[k,j,:len(r)]=r
            iterations[k,j,1]=it;flag[k,j,1]=w
    assert np.isfinite(p).sum()==np.isfinite(fixed).sum()==578
    temp=path.with_suffix('.partial')
    with temp.open('wb') as stream:
        np.savez_compressed(stream,p=p,extended=fixed,iterations=iterations,warning=flag,sig=sig,config=c,ref=ref,model=m)
    temp.replace(path)
    return m,ref,c,flag.sum(axis=(0,1)).tolist()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models',nargs='+',choices=MODELS,default=MODELS)
    parser.add_argument('--targets',nargs='+',choices=['BRUT','NN'],default=['BRUT','NN'])
    parser.add_argument('--first',type=int,default=0);parser.add_argument('--last',type=int,default=49)
    parser.add_argument('--workers',type=int,default=5)
    parser.add_argument('--out',type=Path,default=ROOT/'nouveau_calcul')
    args=parser.parse_args()
    assert 0<=args.first<=args.last<50
    start=time.monotonic();folder=args.out/'lots';folder.mkdir(exist_ok=True,parents=True)
    data=sources()
    tasks=[(m,r,c,folder) for r in args.targets for c in range(args.first,args.last+1) for m in args.models]
    print('jobs',len(tasks),flush=True)
    with ProcessPoolExecutor(max_workers=args.workers,initializer=prepare,initargs=(data,)) as pool:
        futures=[pool.submit(single,t) for t in tasks]
        for j,ft in enumerate(as_completed(futures)):
            print(j+1,'/',len(tasks),round(time.monotonic()-start,1),'s',*ft.result(),flush=True)
if __name__=='__main__':main()
