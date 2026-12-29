#!/usr/bin/env python3
"""Tests de robustesse fixés à l'avance (plan du 23 décembre 2026, avant tout calcul).
A. Deux cibles (règle de l'article ; quatre pentades séparées, chacune de moyenne positive) x deux fenêtres de prédicteurs (avril-juin ; avril-mai).
B. Validation par blocs contigus (1989-1994, 1995-2000, 2001-2005) pour la configuration principale.
Même protocole que la chaîne : lots de imbrique.py, sélection interne de bilan.select, méthodes de alternatives.estimators.
Critère unique : erreur absolue moyenne de l'ensemble contre celle de la climatologie de la même cible."""
import argparse,time
import imbrique as ref
from imbrique import (np,pd,IDS,MODELS,GRID,SEEDS,ROOT,YEARS,load_all,Path,StandardScaler,
                      ProcessPoolExecutor,as_completed)
from bilan import select
from alternatives import estimators
import netCDF4,zipfile,tempfile,os

AUTRES=['Ridge','ExtraTrees','RandomForest']
METHODES=['Climatology','Nested_MLP']+AUTRES
CASES=['M4_AMJ','M4_AM','P4_AMJ','P4_AM']
BLOCS=[np.arange(0,6),np.arange(6,12),np.arange(12,17)]

def donnees(out):
    obs,inputs,*_=load_all(ROOT/'donnees',False)
    src=ref.sources()
    d=pd.read_csv(out/'source_dates.csv');c=d[d.model=='CHIRPS'].sort_values('year')
    np.testing.assert_array_equal(c.year,YEARS);np.testing.assert_array_equal(c.day_mean4,obs['NN'])
    y4=c.day_fourpentads.to_numpy(float);assert np.isfinite(y4).all()
    # les 61 premiers jours des tables vont bien du 1er avril au 31 mai
    with zipfile.ZipFile(ROOT/'donnees'/'tables.zip') as z,tempfile.TemporaryDirectory() as tmp:
        z.extract('tables/CANRCM4/indices_CANRCM4_eval.nc',tmp)
        with netCDF4.Dataset(os.path.join(tmp,'tables/CANRCM4/indices_CANRCM4_eval.nc')) as f:
            t=netCDF4.num2date(f['time'][:91],f['time'].units,getattr(f['time'],'calendar','standard'))
    assert (t[0].month,t[0].day,t[60].month,t[60].day,t[61].month,t[61].day)==(4,1,5,31,6,1)
    cells={}
    for m in MODELS:
        xa,yn=src[m,'NN'];assert inputs[m,'eval'].shape==(17,91,7)
        xm=inputs[m,'eval'][:,:61,:].mean(1)
        cells[m,'M4_AMJ']=(xa,yn);cells[m,'M4_AM']=(xm,yn);cells[m,'P4_AMJ']=(xa,y4);cells[m,'P4_AM']=(xm,y4)
    return cells

def calculer_lots(cells,folder,workers):
    folder.mkdir(exist_ok=True,parents=True)
    data={k:v for k,v in cells.items() if k[1]!='M4_AMJ'}
    tasks=[(m,r,c,folder) for r in CASES[1:] for c in range(len(GRID)) for m in MODELS]
    t0=time.monotonic()
    with ProcessPoolExecutor(max_workers=workers,initializer=ref.prepare,initargs=(data,)) as pool:
        for j,ft in enumerate(as_completed([pool.submit(ref.single,t) for t in tasks])):
            ft.result()
            if (j+1)%50==0:print('lots',j+1,'/',len(tasks),round(time.monotonic()-t0),'s',flush=True)

def lire_lots(folder,nom,m,sig):
    pack=[]
    for c in range(len(GRID)):
        with np.load(folder/f'{nom}_{m}_{c:02d}.npz') as f:
            assert f['config']==c and f['model']==m and f['sig'].item()==sig
            pack.append(f['extended'])
    return np.stack(pack)

def loyo(x,y,pr):
    loss,outer,sel,full=select(pr,y)
    p={'Nested_MLP':outer[sel,IDS],'Climatology':np.empty(17),**{k:np.empty(17) for k in AUTRES}}
    for i in IDS:
        tr=IDS!=i;mu=y[tr].mean();p['Climatology'][i]=mu
        for k in AUTRES:
            reg=estimators(1)[k];reg.fit(x[tr],y[tr]-mu)
            p[k][i]=reg.predict(x[i:i+1]).mean()+mu
    return p

def bloc_job(job):
    m,b,c,x,y=job
    te=BLOCS[b];tr=IDS[~np.isin(IDS,te)]
    def ajuste(tri,tei):
        s=StandardScaler().fit(x[tri]);mu=y[tri].mean();sd=y[tri].std() or 1.
        a,z,q=s.transform(x[tri]),(y[tri]-mu)/sd,s.transform(x[tei])
        ps=[]
        for seed in SEEDS:
            r,it,w=ref.fit(a,z,q,mu,sd,c,seed,100)
            if w:r,it,w=ref.fit(a,z,q,mu,sd,c,seed,2000)
            ps.append(r)
        return np.mean(ps,axis=0)
    interne=np.array([ajuste(tr[tr!=j],np.array([j]))[0] for j in tr])
    return m,b,c,float(np.mean(np.abs(interne-y[tr]))),ajuste(tr,te)

def blocs(cells,workers,configs=None,modeles=None,cible=None):
    configs=list(range(len(GRID))) if configs is None else configs
    modeles=MODELS if modeles is None else modeles
    perte={};sortie={};t0=time.monotonic()
    jobs=[(m,b,c,cells[m,'M4_AMJ'][0],cells[m,'M4_AMJ'][1] if cible is None else cible) for m in modeles for b in range(3) for c in configs]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for j,ft in enumerate(as_completed([pool.submit(bloc_job,q) for q in jobs])):
            m,b,c,l,p=ft.result();perte[m,b,c]=l;sortie[m,b,c]=p
            if (j+1)%100==0:print('blocs',j+1,'/',len(jobs),round(time.monotonic()-t0),'s',flush=True)
    rows=[]
    for m in modeles:
        x,y=cells[m,'M4_AMJ'];y=y if cible is None else cible
        for b,te in enumerate(BLOCS):
            tr=IDS[~np.isin(IDS,te)];mu=y[tr].mean()
            choix=configs[int(np.argmin([perte[m,b,c] for c in configs]))]
            pred={'Climatology':np.full(len(te),mu),'Nested_MLP':sortie[m,b,choix]}
            for k in AUTRES:
                reg=estimators(1)[k];reg.fit(x[tr],y[tr]-mu);pred[k]=reg.predict(x[te])+mu
            for k,v in pred.items():
                rows+=[(m,b+1,int(YEARS[i]),k,float(y[i]),float(q),choix if k=='Nested_MLP' else -1) for i,q in zip(te,v)]
    return pd.DataFrame(rows,columns=['Model','Bloc','Year','Method','Observed','Prediction','Config'])

def scores(df,cle):
    e=df.groupby(cle+['Method','Year']).agg(Observed=('Observed','first'),Prediction=('Prediction','mean')).reset_index();e['Model']='ENSEMBLE'
    tout=pd.concat([df,e],ignore_index=True);rows=[]
    for k,g in tout.groupby(cle+['Model','Method']):
        err=np.abs(g.Prediction-g.Observed)
        r=np.corrcoef(g.Prediction,g.Observed)[0,1] if g.Prediction.std()>1e-9 else np.nan
        rows.append((*k,len(g),err.mean(),np.sqrt(((g.Prediction-g.Observed)**2).mean()),r))
    s=pd.DataFrame(rows,columns=cle+['Model','Method','N','MAE','RMSE','r'])
    ref_=s[s.Method=='Climatology'].set_index(cle+['Model']).MAE
    s['Skill']=[1-a/ref_[tuple(k) if len(k)>1 else k[0]] for a,k in zip(s.MAE,s[cle+['Model']].to_numpy().tolist())]
    return s

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--out',type=Path,default=ROOT/'final');a.add_argument('--workers',type=int,default=2)
    a.add_argument('--essai',action='store_true',help="vérifie le code sur la case déjà connue et sur une cible permutée, sans toucher aux nouvelles cases")
    args=a.parse_args()
    out=args.out if args.out.is_absolute() else ROOT/args.out
    dos=out/'robustesse_cibles'
    cells=donnees(out)
    ref.prepare(cells)                      # signatures de provenance (processus principal)
    def case(nom):
        rows=[]
        for m in MODELS:
            x,y=cells[m,nom]
            pr=lire_lots(out/'lots','NN',m,ref.cache[m,nom][1]) if nom=='M4_AMJ' else lire_lots(dos/'lots',nom,m,ref.cache[m,nom][1])
            for k,v in loyo(x,y,pr).items():
                rows+=[(nom,m,int(YEARS[i]),k,float(y[i]),float(v[i])) for i in IDS]
        return pd.DataFrame(rows,columns=['Case','Model','Year','Method','Observed','Prediction'])
    if args.essai:
        s=scores(case('M4_AMJ'),['Case']);met=pd.read_csv(out/'metrics.csv');met=met[(met.Target=='NN')&(met.Mode=='annual')]
        for r in s.itertuples():
            v=met[(met.Model==r.Model)&(met.Method==r.Method)].MAE.iloc[0]
            assert abs(v-r.MAE)<1e-9,(r.Model,r.Method,v,r.MAE)
        print('ESSAI 1 : la case principale redonne exactement les %d erreurs de la chaîne'%len(s))
        rng=np.random.default_rng(0);yp=rng.permutation(cells['CANRCM4','M4_AMJ'][1]).astype(float)
        b=blocs(cells,args.workers,configs=[0,12,49],modeles=['CANRCM4'],cible=yp)
        assert len(b)==17*5 and b.groupby('Method').size().eq(17).all() and b.Prediction.notna().all() and sorted(b.Year.unique())==list(YEARS)
        assert np.allclose(b[b.Method=='Climatology'].groupby('Bloc').Prediction.nunique(),1)
        print('ESSAI 2 : le test par blocs tourne sur une cible permutée (17 prédictions par méthode, 3 blocs)');return
    dos.mkdir(exist_ok=True,parents=True)
    calculer_lots(cells,dos/'lots',args.workers)
    p=pd.concat([case(n) for n in CASES],ignore_index=True);p.to_csv(dos/'cases_predictions.csv',index=False)
    s=scores(p,['Case']);s.to_csv(dos/'cases_scores.csv',index=False)
    b=blocs(cells,args.workers);b.to_csv(dos/'blocs_predictions.csv',index=False)
    sb=scores(b,[]) if False else scores(b.assign(Case='BLOCS_M4_AMJ'),['Case']);sb.to_csv(dos/'blocs_scores.csv',index=False)
    pd.set_option('display.width',200)
    for nom,t in [('A. deux cibles x deux fenêtres (LOYO)',s),('B. blocs contigus, configuration principale',sb)]:
        e=t[t.Model=='ENSEMBLE'].pivot(index='Case',columns='Method',values='MAE')[METHODES]
        print('\n'+nom+' : erreur absolue moyenne de l\'ensemble (jours)');print(e.round(2).to_string())
        k=t[t.Model=='ENSEMBLE'].pivot(index='Case',columns='Method',values='Skill')[METHODES[1:]]
        print('gain relatif sur la climatologie (positif = meilleur)');print(k.round(3).to_string())
if __name__=='__main__':main()
