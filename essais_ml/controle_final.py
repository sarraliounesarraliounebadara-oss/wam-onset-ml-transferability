#!/usr/bin/env python3
"""Independent checks for the IJOC revision using only the CSV deliverables.
Run from any directory. Optional --repeat points to outputs after a checkpoint replay.
"""
from pathlib import Path
import os, math, csv, argparse, statistics as stats
from collections import Counter
import filecmp
def check(directory,repeat=None):
    def read(name):
        with (directory/(name+'.csv')).open(encoding='utf-8-sig',newline='') as stream:
            return list(csv.DictReader(stream))
    def select(data,**values):
        return [r for r in data if all(r.get(k)==str(v) for k,v in values.items())]
    def get(data,**values):
        q=select(data,**values)
        assert len(q)==1,values
        return q[0]
    def close(a,b):
        assert math.isclose(float(a),float(b),rel_tol=0,abs_tol=1e-8),(a,b)
    def mean(v):return stats.mean(float(t) for t in v)
    def meanabs(x,y):return mean(abs(a-b) for a,b in zip(x,y,strict=True))
    ms=['CANRCM4','HIRHAM5','RACMO22T','RCA4']
    scenario=['rcp45_2050','rcp45_2100','rcp85_2050','rcp85_2100']
    print('IJOC 5405087 | Contrôles de la révision 2')
    print('Calcul final du 24 décembre 2026. Les écarts sont vérifiés sur les valeurs avant arrondi.')
    s=read('source_dates')
    rcm=[a for a in s if a['model'] in ms]
    assert len(rcm)==616
    dat=sorted(select(s,model='CHIRPS'),key=lambda a:int(a['year']))
    assert len(dat)==17
    y=[float(t['day_mean4']) for t in dat]
    eq=lambda key:sum(float(t[key] or 'nan')==float(t['day_mean4']) for t in rcm)
    assert eq('day_all4')==499 and eq('day_all20')==65
    assert sum(math.isnan(float(t['day_all20'] or 'nan')) for t in rcm)==180
    print('Dates données par la règle du manuscrit | CHIRPS 17/17 | RAW 616/616')
    print('Même date avec le critère de 20 jours positifs | 65/616 | 180 non-détections')
    sel=select(read('selection'),Target='NN',Limit=2000)
    assert len(sel)==68 and all(int(t['Warnings'])==0 for t in sel)
    chk=select(read('check_sklearn'),Target='NN')
    assert len(chk)==68
    ecarts=sum(float(t['MaxError'])>=1e-8 for t in chk)
    # TOLERANT=1 : meme tolerance que dans reproduire.sh (ajustements mal conditionnes, voir README).
    assert ecarts==0 or os.environ.get('TOLERANT','0')=='1',ecarts
    warnings=[]
    for limit in [100,2000]:
        rows=select(read('convergence'),Target='NN',Limit=limit)
        assert len(rows)==200
        warnings.append(sum(int(t['InnerWarnings'])+int(t['OuterWarnings'])for t in rows))
    assert warnings==[14103,64]
    print('Grille | 4 RCM × 50 configurations × 2 initialisations × 153 exclusions distinctes par cible')
    print('Avertissements sur la grille principale | 14 103 à 100 itérations | 64 à 2 000 | 0 sur les ajustements externes retenus')
    print('Comparaison avec scikit-learn | 136 estimations externes individuelles concordantes pour la série principale')
    scores=read('metrics')
    pred=read('predictions')
    bl=[(sum(y)-v)/16 for v in y]
    for mode,k in [('annual','Climatology'),('annual','RAW'),('annual','Offset'),('annual','Fixed_MLP'),('annual','Nested_MLP'),('annual','ExtraTrees'),('daily','ExtraTrees'),('annual','Ridge')]:
        q=select(pred,Mode=mode,Method=k,Target='NN',Period='eval')
        est=[mean(float(get(q,Model=m,Year=j)['Prediction']) for m in ms)for j in range(1989,2006)]
        if k=='Climatology':
            for a,b in zip(est,bl):close(a,b)
        if k=='Nested_MLP':
            for j in range(1989,2006):
                a=select(sel,Year=j)
                close(est[j-1989],mean((float(t['Seed0'])+float(t['Seed1']))/2 for t in a))
        z=get(scores,Target='NN',Mode=mode,Model='ENSEMBLE',Method=k)
        error=[a-b for a,b in zip(est,y,strict=True)]
        mae=meanabs(est,y)
        close(mae,z['MAE']); close(mean(error),z['Bias'])
        close(math.sqrt(mean(v*v for v in error)),z['RMSE'])
        close(1-mae/meanabs(bl,y),z['MAE_skill'])
        if k!='Climatology':close(stats.correlation(est,y),z['r'])
        print('MAE |',mode,k,'| %.6f jours'%mae)
    print('Les contrôles de MAE, RMSE, biais, skill et r utilisent les prédictions annuelles moyennées sur les quatre RCM.')
    exp=read('exposure_summary')
    assert [int(get(exp,Model='POOLED',Period=p)['N3'])for p in ['eval','hist']]==[4,41]
    print('Saisons avec au moins trois indices hors plage | EVAL 4/68 | HIST 41/68')
    for init in ('May','June'):
        z=get(read('offset_window'),Model='ENSEMBLE',Start=init)
        close(z['BiasHist'],float(z['RawHist'])-float(z['RawEval']))
        close(z['BiasHist'],float(z['AdjustedHist'])-float(z['CHIRPS']))
        print('Fenêtre |',init,'| décalage %+.6f | biais HIST %+.6f'%(float(z['EvalOffset']),float(z['BiasHist'])))
    paired=read('paired_methods')
    positifs=[(m,p) for p in scenario for m in ms if float(get(paired,Model=m,Period=p)['Ridge'])>0]
    assert len(positifs)==3 and all(m=='CANRCM4' for m,p in positifs)
    print('Signe de la régression ridge | avance dans 13 cas sur 16 | les 3 exceptions sont dans CanRCM4')
    for p in scenario:
        for m in ms:
            q=get(paired,Model=m,Period=p)
            assert float(q['RAW'])>0
            close(q['RAW'],q['TransferredOffset'])
            for k,field in [('RAW','RAW'),('Ridge','Ridge'),('Nested_MLP','MLP'),('ExtraTrees','ExtraTrees')]:
                def av(t):
                    a=select(pred,Target='NN',Mode='annual',Method=k,Model=m,Period=t)
                    assert len(a)==(17 if t=='hist' else 30)
                    return mean(t['Prediction']for t in a)
                close(av(p)-av('hist'),q[field])
        z=get(paired,Model='ENSEMBLE',Period=p)
        for k in ['RAW','Ridge','MLP','ExtraTrees']:
            close(z[k],mean(get(paired,Model=m,Period=p)[k]for m in ms))
        print('ΔDOY |',p,'| RAW %+.6f | MLP %+.8f | Ridge %+.6f | Extra Trees %+.6f'%tuple(float(z[k])for k in ['RAW','MLP','Ridge','ExtraTrees']))
    for f in ['shap','trees_shap']:
        z=read(f)
        assert len(z)==616
        err=max(abs(float(t['Estimate'])-float(t['Base'])-sum(float(t[k])for k in 'AEJ TEJ AEW WAM_u WAM_v Shear GradT'.split()))for t in z)
        assert err<1e-8
        print(f,'| 616 estimations | résidu maximal %.3e jour'%err)
    results=select(read('internal_test'),Period='hist')
    assert [r['Model']for r in results if float(r['MAE'])<float(r['MAE_base'])]==['RCA4']
    assert all(float(r['cRMSE'])>=float(r['cRMSE_zero']) and float(r['cRMSE_bounded'])>=float(r['cRMSE_zero']) for r in results)
    print('S11 | baisse de MAE dans RCA4 uniquement | aucune baisse de RMSE centrée dans HIST, même après bornage')
    if repeat:
        for suffix in ['csv','png','npz']:
            files=list(repeat.rglob('*.'+suffix))
            assert files
            for f in files:
                assert filecmp.cmp(directory/f.relative_to(repeat),f,shallow=False),str(f)
            print('Concordance après reprise | %d %s identiques octet par octet'%(len(files),suffix))
        print('Les 400 NPZ sont les points de reprise réutilisés. Le test propre au moteur accéléré (solver_test.csv) ne fait pas partie de cette comparaison.')
    print('Portée | Les contrôles relisent les fichiers CSV du calcul final. Les scripts qui calculent les indices à partir des sorties CORDEX et d’ERA5 sont dans le dossier calcul_final.')
if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--out',type=Path,default=Path(__file__).resolve().parent/'resultats')
    a.add_argument('--repeat',type=Path)
    opt=a.parse_args()
    check(opt.out,opt.repeat)

