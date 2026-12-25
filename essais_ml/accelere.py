"""Mêmes poids initiaux, objectif et gradients que le MLP à sortie scalaire.
Évalue L-BFGS-B avec les deux plafonds sur une même trajectoire. Les tableaux
de travail suivent l'interface SciPy 1.17.0. Le script imbrique.py est la
version de référence entièrement en scikit-learn.
"""
from imbrique import np,GRID,fit,SEEDS,SPLITS,ROOT,Path
import imbrique as ref
from scipy.optimize import _lbfgsb
from functools import lru_cache
import time,os
@lru_cache(maxsize=None)
def theta(c,seed):
    layers=(7,)+GRID[c][0]+(1,)
    rng=np.random.RandomState(seed)
    W=[];B=[];pos=0;shapes=[]
    for n,h in zip(layers,layers[1:]):
        w=np.sqrt(6./(n+h))
        W.append(rng.uniform(-w,w,(n,h)).ravel());B.append(rng.uniform(-w,w,h))
        shapes.append(((n,h),slice(pos,pos+n*h)))
        pos+=n*h
    offsets=[]
    for h in layers[1:]:
        offsets.append(slice(pos,pos+h));pos+=h
    return np.concatenate(W+B),shapes,offsets

def fast(x,y,b,mu,sd,c,seed):
    init,sh,bi=theta(c,seed)
    t=init.copy(); n=t.size; alpha=GRID[c][1]; relu=GRID[c][2]=='relu'
    N=len(x);y=y.reshape(-1,1)
    w=[t[s].reshape(dim) for dim,s in sh];wt=[v.T for v in w];bias=[t[s] for s in bi]
    layer_count=len(sh);nlast=layer_count-1
    f=np.array(0.0);g=np.zeros(n)
    gw=[g[s].reshape(dim) for dim,s in sh];gb=[g[s] for s in bi]
    A=[x]+[None]*layer_count
    # maxcor=10, maxls=20, ftol=2.220446049250313e-09, gtol=1e-3.
    task=np.zeros(2,dtype=np.int32)
    params=(10,t,np.zeros(n),np.zeros(n),np.zeros(n,dtype=np.int32),f,g,1.e7,.001,
        np.zeros(25*n+1180),np.zeros(3*n,dtype=np.int32),task,np.zeros(4,dtype=np.int32),
        np.zeros(44,dtype=np.int32),np.zeros(29),20,np.zeros(2,dtype=np.int32))
    def forward(data):
        z=data
        for i in range(layer_count):
            z=z@w[i];z+=bias[i]
            if i<nlast:
                if relu:np.maximum(z,0.,out=z)
                else:np.tanh(z,out=z)
            A[i+1]=z
        return z
    niter=0;nev=0;first=None;done=False
    iw=[v.ravel() for v in w]
    while True:
        _lbfgsb.setulb(*params)
        status=task[0]
        if status==3:
            delta=forward(x)-y
            value=(delta**2).sum()/N*.5
            l2=0
            for v in iw:l2+=np.dot(v,v)
            f[...]=value+.5*alpha*l2/N
            for i in range(nlast,-1,-1):
                a=A[i]
                grad=a.T@delta
                grad+=alpha*w[i];grad/=N;gw[i][:]=grad
                gb[i][:]=delta.sum(axis=0)/N
                if i:
                    delta=delta@wt[i]
                    if relu:delta[a==0]=0
                    else:delta*=1.-a**2
            nev+=1
        elif status==1:
            niter+=1
            if niter==100:
                first=forward(b).ravel()*sd+mu
            if niter>=2000 or nev>15000:break
        else:
            done=status==4;break
    last=forward(b).ravel()*sd+mu
    if first is None:first=last
    return first,last,[min(niter,100),niter],[niter>=100 or not done,not done]
def check(data):
    ref.prepare(data)
    checks=[]
    for c in [0,1,6,9,10,13,20,23,32,35,40,47,48,49]:
        for seed in SEEDS:
            k=(c*3+seed*137)%153
            inp=ref.cache[ref.MODELS[(c+seed)%4],'NN'][0][k]
            r=fast(*inp,c,seed)
            for m,lim in enumerate([100,2000]):
                v,it,flag=fit(*inp,c,seed,lim)
                diff=np.max(abs(v-r[m]))
                assert it==r[2][m] and flag==r[3][m] and diff<1.e-9,(c,seed,k,lim,v,it,flag,r)
                checks.append((c,seed,k,lim,diff,it,flag))
    print('Verified against sklearn',len(checks),'maximum discrepancy',max(q[4] for q in checks),flush=True)
    return checks
def runjob(job):
    m,tag,c,path=job
    folds,sig=ref.cache[m,tag]
    file=path/f'{tag}_{m}_{c:02d}.npz'
    if file.exists():
        with np.load(file) as F: assert F['sig'].item()==sig and F['p'].shape==(153,2,2)
        return m,tag,c,'reused'
    a=np.full((153,2,2),np.nan);d=a.copy()
    its=np.zeros_like(a,dtype='int32');wf=np.zeros_like(a,dtype='bool')
    for k,data in enumerate(folds):
        for j,s in enumerate(SEEDS):
            r,l,its[k,j],wf[k,j]=fast(*data,c,s)
            a[k,j,:len(r)]=r;d[k,j,:len(l)]=l
    assert np.isfinite(a).sum()==np.isfinite(d).sum()==578
    temp=file.with_suffix('.tmp')
    with temp.open('wb') as f:
        np.savez_compressed(f,p=a,extended=d,iterations=its,warning=wf,sig=sig,config=c,ref=tag,model=m,engine='lbfgsb')
    temp.replace(file)
    return m,tag,c,wf.sum(axis=(0,1)).tolist()
def main():
    a=ref.argparse.ArgumentParser(description=__doc__)
    a.add_argument('--out',type=Path,default=ROOT/'nouveau_calcul')
    a.add_argument('--test-only',action='store_true')
    a.add_argument('--workers',type=int,default=3)
    a.add_argument('--targets',nargs='+',choices=['NN','BRUT'],default=['NN','BRUT'])
    a.add_argument('--models',nargs='+',choices=ref.MODELS,default=ref.MODELS)
    a.add_argument('--first',type=int,default=0);a.add_argument('--last',type=int,default=49)
    opts=a.parse_args()
    start=time.monotonic();data=ref.sources()
    checkrows=check(data)
    opts.out.mkdir(exist_ok=True,parents=True)
    ref.pd.DataFrame(checkrows,columns=['cfg','seed','split','limit','max_diff','n_iter','warning']).to_csv(opts.out/'solver_test.csv',index=False)
    if opts.test_only:return
    folder=opts.out/'lots';folder.mkdir(exist_ok=True)
    jobs=[(m,r,c,folder) for r in opts.targets for c in range(opts.first,opts.last+1) for m in opts.models]
    with ref.ProcessPoolExecutor(max_workers=opts.workers,initializer=ref.prepare,initargs=(data,)) as pool:
        futures=[pool.submit(runjob,j) for j in jobs]
        for j,f in enumerate(ref.as_completed(futures)):
            print(j+1,'/',len(jobs),round(time.monotonic()-start,1),'s',*f.result(),flush=True)
if __name__=='__main__':main()
