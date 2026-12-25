#!/usr/bin/env python3
"""Figures vectorielles et versions Word. Exécuter après bilan.py."""
from validation import (np,pd,Path,ROOT,YEARS,P,MODELS,FEATURES,load_all,years_for,ZipFile,TemporaryDirectory,argparse)
from controle_pluie import file_data,yds,rules
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
import string
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':10.2,
'axes.titlepad':8,'axes.labelsize':9.2,'axes.spines.top':False,'axes.spines.right':False,
'axes.linewidth':.65,'axes.edgecolor':'#86929c','xtick.major.size':2.8,'ytick.major.size':2.8,
'axes.labelcolor':'#162b40','text.color':'#122636','axes.titlecolor':'#0a2e47',
'xtick.color':'#293e4b','ytick.color':'#293e4b','legend.frameon':False,'legend.fontsize':8.4,
'pdf.fonttype':42,'ps.fonttype':42,'lines.linewidth':1.45,'savefig.dpi':390})
ink='#112d42';blue='#007394';rust='#b84e22';purple='#765296';teal='#05836c';light='#e1e6e9'
colors=[blue,rust,teal,purple]
mnames=['CanRCM4','HIRHAM5','RACMO22T','RCA4']
names=['AEJ','TEJ','AEW',r'$U$',r'$V$',r'$S$',r'$G_t$']
periods=[P[2],P[4],P[3],P[5]]
titles=['RCP4.5   2036–2065','RCP4.5   2071–2100','RCP8.5   2036–2065','RCP8.5   2071–2100']
cmap=LinearSegmentedColormap.from_list('bi',['#94401c','#db8852','#f8f6f1','#76b9c9','#00506f'],N=500)
mag=LinearSegmentedColormap.from_list('mag',['#f5f8f8','#8cc8c2','#005950'],N=500)
# contributions SHAP signées : positif (date plus tardive) en brun, négatif en bleu, comme les barres de la figure 6
shapmap=cmap.reversed()
def label(ax,i,title):
    ax.set_title('('+string.ascii_lowercase[i]+')  '+title,loc='left',fontweight='medium')
def linepanel(ax):
    ax.set_axisbelow(True);ax.grid(axis='y',color=light,lw=.6)
def hmap(ax,A,x,y,v=1,positive=False,size=8,dec=2,rotate=0,compact=False,sep=None,cm=None):
    a=np.asarray(A);m,n=a.shape
    ax.imshow(a,aspect='auto',cmap=cm or (mag if positive else cmap),vmin=0 if positive else -v,vmax=v,interpolation='nearest')
    ax.set_xticks(np.arange(n),x,fontsize=size+.2,rotation=rotate,ha='right' if rotate else 'center')
    ax.set_yticks(np.arange(m),y,fontsize=size+.3)
    ax.tick_params(length=0,pad=4)
    for s in ax.spines.values():s.set_visible(False)
    for i in range(m):
        for j in range(n):
            t=a[i,j]
            if not np.isfinite(t):continue
            val=f'{t:.{dec}f}'.replace('-','−')
            if val=='−0.'+'0'*dec:val=val[1:]
            if compact:val=val.replace('0.','.').replace('1.00','1')
            ax.text(j,i,val,va='center',ha='center',fontsize=size,
                color='white' if abs(t)/v>(.68 if positive else .69) else ink)
    ax.set_xticks(np.arange(n+1)-.5,minor=True);ax.set_yticks(np.arange(m+1)-.5,minor=True)
    ax.grid(which='minor',color='white',linewidth=1.2);ax.tick_params(which='minor',length=0)
    if sep is not None:ax.axhline(sep-.5,color='white',lw=4.2,zorder=3)
def fig_winds(dat,save):
    """Indices de vent zonal AMJ, EVAL et HIST, quatre RCM et leur moyenne arithmétique année par année. Echelle commune par indice."""
    cols=[(0,'AEJ, 600 hPa'),(1,'TEJ, 200 hPa'),(5,'$S$, 200–850 hPa'),(3,'$U$, 850 hPa')]
    fig,axs=plt.subplots(5,4,figsize=(7.7,8.75),sharex=True,sharey='col')
    rows=[]
    serie=lambda m,p,k:dat[m,p].mean(1)[:,k] if m!='MEAN' else np.mean([dat[q,p].mean(1)[:,k] for q in MODELS],axis=0)
    for i,(m,mn) in enumerate(zip(MODELS+['MEAN'],mnames+['Ensemble mean'])):
        for j,(k,head) in enumerate(cols):
            w=axs[i,j];linepanel(w)
            for p,col in [('eval',blue),('hist',rust)]:
                v=serie(m,p,k)
                w.plot(YEARS,v,marker='o',ms=2.2,lw=1.15,color=col,label=p.upper())
                r1=np.corrcoef(v[:-1],v[1:])[0,1]
                if m!='MEAN':rows.append((m,p,FEATURES[k],r1))
            w.text(.03,.035,(r'$r_1$ = %.2f' % r1).replace('-','−'),transform=w.transAxes,fontsize=7.6,color=rust,
                bbox=dict(facecolor='white',edgecolor='none',pad=.6,alpha=.85))
            w.set_title('('+string.ascii_lowercase[4*i+j]+')'+('  '+head if i==0 else ''),loc='left',fontsize=9.0,fontweight='medium',pad=3)
            if j==0:w.set_ylabel(mn+'\n(m s$^{-1}$)',fontsize=8.8)
            w.tick_params(labelsize=7.8)
            w.set_xticks([1989,1997,2005]);w.set_xticks(YEARS,minor=True);w.tick_params(which='minor',length=1.6)
    for j,(k,head) in enumerate(cols):
        allv=np.concatenate([dat[m,p].mean(1)[:,k] for m in MODELS for p in ['eval','hist']])
        lo,hi=allv.min(),allv.max();rng=hi-lo
        axs[0,j].set_ylim(lo-.24*rng,hi+.06*rng)
        if lo<0<hi:
            for i in range(5):axs[i,j].axhline(0,lw=.6,color='#9aa4ab',zorder=1)
    fig.legend(*axs[0,0].get_legend_handles_labels(),loc='lower center',ncol=2,bbox_to_anchor=(.5,-.03))
    fig.subplots_adjust(wspace=.34,hspace=.27,left=.1,right=.99,top=.94,bottom=.06)
    save(fig,'S2')
    return pd.DataFrame(rows,columns=['Model','Period','Predictor','r_lag1'])
def fig_shap(v,y,save):
    """Contribution SHAP absolue moyenne du MLP imbriqué sur les 17 saisons retirées, par RCM et moyenne d'ensemble (tableau S10)."""
    e=v[v.Period=='eval'].copy();e['dev']=e.Estimate-e.Base
    A=np.stack([e[e.Model==m][FEATURES].abs().mean().to_numpy(dtype=float) for m in MODELS])
    n1=[int((e[e.Model==m].dev.abs()>1).sum()) for m in MODELS];assert all(len(e[e.Model==m])==17 for m in MODELS)
    R=np.vstack([A,A.mean(0)]);top=R.max()
    fig,axs=plt.subplots(3,2,figsize=(7.6,8.2));axs.flat[5].axis('off')
    for i,(w,vals,mn) in enumerate(zip(axs.flat,R,mnames+['Ensemble mean'])):
        label(w,i,mn);w.set_xlim(0,top*1.2);w.set_ylim(-.6,6.6)
        w.barh(6-np.arange(7),vals,color=blue if i<4 else ink,height=.62,zorder=2)
        for j,c in enumerate(vals):w.text(c+.012*top,6-j,'%.2f'%c,fontsize=7.6,va='center',ha='left')
        w.set_yticks(range(6,-1,-1),names);w.grid(axis='x',lw=.6,color=light);w.set_axisbelow(True);w.xaxis.set_major_locator(MaxNLocator(nbins=6))
        if i>=3:w.set_xlabel('Mean absolute contribution (days)')
        # note à droite, à la hauteur de U, V et S : aucune barre ni étiquette ne doit y arriver
        assert vals[3:6].max()+.11*top<.66*top*1.2,(mn,vals[3:6])
        w.text(.98,(2+.6)/7.2,'Seasons beyond one day\nfrom the baseline: '+('%d of 17'%n1[i] if i<4 else '%d of 68'%sum(n1)),transform=w.transAxes,ha='right',va='center',fontsize=7.6,linespacing=1.3,color='#3c4f5c')
    fig.subplots_adjust(wspace=.3,hspace=.34,left=.07,right=.99,top=.96,bottom=.07)
    save(fig,6)
    return R
def fig_shap_all(v,save):
    """Contributions SHAP signées du MLP imbriqué pour les 17 saisons retirées de chaque RCM, et moyenne arithmétique des quatre RCM."""
    e=v[v.Period=='eval'].copy();cap=10.0
    A={m:e[e.Model==m].sort_values('Year')[FEATURES].to_numpy(dtype=float).T for m in MODELS}
    D={m:(e[e.Model==m].sort_values('Year').Estimate-e[e.Model==m].sort_values('Year').Base).to_numpy(dtype=float) for m in MODELS}
    for m in MODELS:
        assert A[m].shape==(7,17) and np.allclose(A[m].sum(0),D[m],atol=1e-8)
    A['MEAN']=np.mean([A[m] for m in MODELS],axis=0);D['MEAN']=np.mean([D[m] for m in MODELS],axis=0)
    fig,axs=plt.subplots(5,1,figsize=(7.7,9.6),sharex=True)
    for i,(w,m,mn) in enumerate(zip(axs,MODELS+['MEAN'],mnames+['Ensemble mean'])):
        a=np.vstack([A[m],D[m]]);w.imshow(a,aspect='auto',cmap=shapmap,vmin=-cap,vmax=cap,interpolation='nearest')
        for r in range(8):
            for c in range(17):
                t=a[r,c]
                if abs(t)<.05:
                    w.text(c,r,'0.0',va='center',ha='center',fontsize=6.0,color='#a3adb4');continue
                w.text(c,r,('%+.1f'%t).replace('-','−'),va='center',ha='center',fontsize=6.4,color='white' if abs(t)/cap>.69 else ink,fontweight='medium' if r==7 else 'normal')
        w.set_yticks(np.arange(8),names+['Sum'],fontsize=7.8);w.set_xticks(np.arange(17),[str(t) for t in YEARS],fontsize=7.4)
        w.tick_params(length=0,pad=3)
        for sp in w.spines.values():sp.set_visible(False)
        w.set_xticks(np.arange(18)-.5,minor=True);w.set_yticks(np.arange(9)-.5,minor=True)
        w.grid(which='minor',color='white',linewidth=1.0);w.tick_params(which='minor',length=0)
        w.axhline(6.5,color='white',lw=3.4,zorder=3)
        if m!='MEAN':
            c0=int(np.abs(D[m]).argmax());w.add_patch(Rectangle((c0-.5,-.5),1,8,fill=False,edgecolor=ink,lw=1.0,zorder=4,clip_on=False))
        label(w,i,mn);w.title.set_fontsize(9.2);w.title.set_position((0,1));w.set_title('('+string.ascii_lowercase[i]+')  '+mn,loc='left',fontweight='medium',fontsize=9.2,pad=4)
    sm=plt.cm.ScalarMappable(cmap=shapmap,norm=plt.Normalize(-cap,cap));cb=fig.colorbar(sm,ax=axs,orientation='horizontal',fraction=.018,pad=.035,aspect=60,extend='both')
    cb.set_label('Contribution to the estimated date (days)',fontsize=8.4);cb.ax.tick_params(labelsize=7.6,length=2);cb.outline.set_visible(False)
    save(fig,'S4')
def fig_validation(get,save):
    """Validation des indices AMJ annuels contre ERA5 : diagramme de Taylor (corrélations de 1 à −0,2, rayon 2,5) et biais standardisé."""
    ag=get('agreement');era=pd.read_csv(ROOT/'annual_predictors_AMJ.csv')
    sd=era[era.Dataset=='ERA5'][FEATURES].std(ddof=0)
    fig=plt.figure(figsize=(7.4,9.4))
    ax=fig.add_axes([.01,.365,.98,.60]);ax.set_aspect('equal');ax.axis('off')
    rmax=2.5;rlow=-.2;tmax=np.arccos(rlow);th=np.linspace(0,tmax,500);tc='#293e4b'
    # tous les points doivent tenir dans le secteur dessiné
    assert ag.SDRatio.max()<rmax and ag.r.min()>rlow,(ag.SDRatio.max(),ag.r.min())
    for s0 in [.5,1.5,2.]:ax.plot(s0*np.cos(th),s0*np.sin(th),color=light,lw=.6,zorder=0)
    rt=[1,.99,.95,.9,.8,.7,.6,.5,.4,.3,.2,.1,0,-.1,-.2]
    for r in rt:
        a=np.arccos(r)
        if r>rlow:ax.plot([0,rmax*np.cos(a)],[0,rmax*np.sin(a)],color=light,lw=.6,zorder=0)
        ax.text(1.06*rmax*np.cos(a),1.06*rmax*np.sin(a),('%g'%r).replace('-','−'),ha='center',va='center',fontsize=7.6,color=tc)
    for c in [.5,1.,1.5,2.]:
        tt=np.linspace(0,np.pi,800);x=1+c*np.cos(tt);yy=c*np.sin(tt)
        ok=(x*x+yy*yy<=rmax*rmax)&(np.arctan2(yy,x)<=tmax)
        ax.plot(x[ok],yy[ok],color='#aab6bd',lw=.6,ls=':',zorder=0)
    ax.plot(rmax*np.cos(th),rmax*np.sin(th),color='#86929c',lw=.8)
    ax.plot([0,rmax],[0,0],color='#86929c',lw=.8);ax.plot([0,rmax*np.cos(tmax)],[0,rmax*np.sin(tmax)],color='#86929c',lw=.8)
    ax.plot(np.cos(th),np.sin(th),color=ink,lw=.9,ls='--',zorder=1)
    for s0 in [0,.5,1,1.5,2,2.5]:ax.text(s0,-.13,('%g'%s0),ha='center',va='top',fontsize=7.6,color=tc)
    ax.plot(1,0,marker='*',ms=10.5,color=ink,zorder=6,clip_on=False)
    # l'étiquette ERA5 est à droite de l'étoile, au-dessus de l'axe : aucun point n'est tracé dans cette zone (contrôle ci-dessous)
    ax.text(1.085,.03,'ERA5',ha='left',va='bottom',fontsize=8,color=ink,zorder=6)
    ax.text(.95,2.9,'Correlation with ERA5',ha='center',va='center',fontsize=8.8)
    ax.text(1.25,-.42,'Normalised standard deviation',ha='center',va='top',fontsize=8.8)
    marks=['o','s','^','D','v','P','*']
    for i,m in enumerate(MODELS):
        for j,k in enumerate(FEATURES):
            q=ag[(ag.Model==m)&(ag.Predictor==k)].iloc[0]
            ax.plot(q.SDRatio*q.r,q.SDRatio*np.sqrt(1-q.r**2),marker=marks[j],ms=6.2 if marks[j]!='*' else 8.8,color=colors[i],mec='white',mew=.5,ls='none',zorder=5)
    E=era[era.Dataset=='ERA5'].sort_values('Year')[FEATURES].to_numpy();Z=era[era.Dataset=='ENSEMBLE'].sort_values('Year')[FEATURES].to_numpy()
    for j in range(7):
        r=np.corrcoef(Z[:,j],E[:,j])[0,1];s0=Z[:,j].std()/E[:,j].std()
        ax.plot(s0*r,s0*np.sqrt(1-r**2),marker=marks[j],ms=6.4 if marks[j]!='*' else 9.2,mfc='none',mec=ink,mew=1.15,ls='none',zorder=5.5)
    pts=np.array([(q.SDRatio*q.r,q.SDRatio*np.sqrt(1-q.r**2)) for q in ag.itertuples()]+[(Z[:,j].std()/E[:,j].std()*np.corrcoef(Z[:,j],E[:,j])[0,1],Z[:,j].std()/E[:,j].std()*np.sqrt(1-np.corrcoef(Z[:,j],E[:,j])[0,1]**2)) for j in range(7)])
    assert not ((pts[:,0]>1.03)&(pts[:,0]<1.45)&(pts[:,1]<.17)).any(),'un point passerait sous l étiquette ERA5'
    ax.set_xlim(-.8,3.95);ax.set_ylim(-.62,3.02)
    hm=[Line2D([0],[0],marker='o',ls='none',color=c,mec='white',ms=7) for c in colors]+[Line2D([0],[0],marker='o',ls='none',mfc='white',mec=ink,mew=1.15,ms=6.2)]
    hi=[Line2D([0],[0],marker=mk,ls='none',color='#5c6b75',ms=6.5 if mk!='*' else 9) for mk in marks]
    fig.legend(hm,mnames+['Ensemble mean'],loc='upper left',bbox_to_anchor=(.8,.925),fontsize=8,title='RCM',title_fontsize=8.2,alignment='left')
    fig.legend(hi,names,loc='upper left',bbox_to_anchor=(.8,.775),fontsize=8,title='Index',title_fontsize=8.2,alignment='left')
    fig.text(.015,.985,'(a)  Annual AMJ indices against ERA5, 1989–2005',fontsize=10.2,fontweight='medium',color='#0a2e47',va='top')
    b=fig.add_axes([.12,.034,.86,.255])
    z=ag.assign(z=ag.Bias/ag.Predictor.map(sd)).pivot(index='Model',columns='Predictor',values='z').loc[MODELS,FEATURES].to_numpy()
    np.testing.assert_allclose(z.mean(0),(Z.mean(0)-E.mean(0))/E.std(0),atol=1e-5)
    hmap(b,np.vstack([z,z.mean(0)]),names,mnames+['Ensemble mean'],v=5.0,size=8.6,dec=1,sep=4)
    label(b,1,'EVAL minus ERA5 mean, in ERA5 interannual standard deviations')
    save(fig,'S1')
def fig_dshap(get,save):
    """Changement des contributions SHAP signées de la régression ridge annuelle, futur moins HIST."""
    rt=get('ridge_terms')
    per=[('rcp45_2050','rcp85_2050','2036–2065'),('rcp45_2100','rcp85_2100','2071–2100')]
    rows=MODELS+['ENSEMBLE'];rn=mnames+['Ensemble mean']
    def vals(m,p):
        if m=='ENSEMBLE':return np.mean([vals(k,p) for k in MODELS],axis=0)
        g=rt[(rt.Model==m)&(rt.Period==p)].set_index('Predictor').loc[FEATURES].Contribution.to_numpy()
        return np.r_[g,g.sum()]
    allv=np.array([vals(m,p) for m in rows for a,b2,_ in per for p in (a,b2)])
    lo=np.floor(allv.min()/2)*2-1;hi=np.ceil(allv.max()/2)*2+3
    # la ligne des sommes est en haut à droite : aucune barre de V, S, G_T ou Sum ne doit monter jusque-là
    assert allv[:,4:].max()<lo+.84*(hi-lo),(allv[:,4:].max(),lo,hi)
    fig,axs=plt.subplots(5,2,figsize=(7.4,9.0),sharex=True,sharey=True)
    xs=np.r_[np.arange(7),7.6];w=.36
    for i,(m,mn) in enumerate(zip(rows,rn)):
        for j,(a,b2,tl) in enumerate(per):
            ax=axs[i,j];linepanel(ax);ax.axhline(0,color=ink,lw=.7)
            tots=[]
            for s,(p,col,lab) in enumerate([(a,blue,'RCP4.5'),(b2,rust,'RCP8.5')]):
                v=vals(m,p);tots.append((v[7],col))
                ax.bar(xs[:7]+(s-.5)*w,v[:7],w,color=col,zorder=3,label=lab)
                ax.bar(xs[7]+(s-.5)*w,v[7],w,color=col,edgecolor=ink,lw=.8,hatch='////',zorder=3)
            ax.text(.985-.35,.955,'Sum',transform=ax.transAxes,ha='right',va='top',fontsize=7.4,color='#5c6b75')
            for s,(t,col) in enumerate(tots):
                ax.text(.985-.175*(1-s),.955,('%+.2f'%t).replace('-','−'),transform=ax.transAxes,ha='right',va='top',fontsize=7.6,color=col,fontweight='medium')
            ax.axvline(7.0,ymax=.84,color='#9aa4ab',lw=.7,ls=':')
            ax.set_ylim(lo,hi);ax.set_xlim(-.7,8.35)
            if i==0:ax.set_title(tl,fontweight='medium')
            if j==0:ax.set_ylabel(mn+'\n(days)',fontsize=8.6)
            ax.text(.015,.95,'('+'abcdefghij'[2*i+j]+')',transform=ax.transAxes,fontsize=8.4,va='top')
    axs[-1,0].set_xticks(xs,names+['Sum'],fontsize=8.2);axs[-1,1].set_xticks(xs,names+['Sum'],fontsize=8.2)
    fig.legend(*axs[0,0].get_legend_handles_labels(),loc='lower center',ncol=2,bbox_to_anchor=(.5,-.012))
    fig.subplots_adjust(wspace=.08,hspace=.22,left=.12,right=.99,top=.96,bottom=.07)
    save(fig,'DSHAP')
    return allv
def fig_dates(get,y,save):
    """Distribution des dates annuelles : CHIRPS, ERA5, RAW et MLP imbriqué, EVAL et HIST."""
    a=get('source_dates');f=get('predictions').query("Target=='NN' and Mode=='annual' and Method=='Nested_MLP'")
    era=a[a.model=='ERA5'].sort_values('year').day_mean4.to_numpy()
    def raw(m,p):
        if m=='ENSEMBLE':return np.mean([raw(k,p) for k in MODELS],axis=0)
        return a[(a.model==m)&(a.period==p)].sort_values('year').day_mean4.to_numpy()
    def mlp(m,p):return f[(f.Model==m)&(f.Period==p)].sort_values('Year').Prediction.to_numpy()
    fig,ax=plt.subplots(figsize=(7.6,3.8));linepanel(ax)
    sets=[('EVAL RAW','#9fcbdb',lambda m:raw(m,'eval')),('EVAL nested MLP',blue,lambda m:mlp(m,'eval')),
          ('HIST RAW','#e6b49a',lambda m:raw(m,'hist')),('HIST nested MLP',rust,lambda m:mlp(m,'hist'))]
    pos=[0,1.35];data=[y,era];cols=[ink,'#7d8a94'];start=3.0
    for g,m in enumerate(MODELS+['ENSEMBLE']):
        for s,(lab,col,fn) in enumerate(sets):
            pos.append(start+g*2.6+s*.55);data.append(fn(m));cols.append(col)
    bp=ax.boxplot(data,positions=pos,widths=.45,patch_artist=True,whis=1.5,showfliers=True,
        medianprops=dict(color=ink,lw=1),flierprops=dict(marker='o',ms=2.5,mfc='none',mec='#5c6b75'),
        whiskerprops=dict(color='#5c6b75',lw=.8),capprops=dict(color='#5c6b75',lw=.8),boxprops=dict(lw=.7,color='#5c6b75'))
    for patch,c in zip(bp['boxes'],cols):patch.set_facecolor(c)
    bp['medians'][0].set(color='white',zorder=5)
    for x0,d0,c in zip(pos,data,cols):
        if np.subtract(*np.percentile(d0,[75,25]))<1:ax.plot([x0-.22,x0+.22],[np.median(d0)]*2,color=c,lw=3.2,solid_capstyle='butt',zorder=4)
    ax.axhline(y.mean(),color=ink,lw=.9,ls='--',zorder=0)
    ax.axhline(121,color='#7d8a94',lw=.8,ls=':',zorder=0);ax.text(-.5,122,'1 May',fontsize=7.5,color='#5c6b75',ha='left',va='bottom')
    centres=[0,1.35]+[start+g*2.6+.825 for g in range(5)]
    ax.set_xticks(centres,['CHIRPS','ERA5']+mnames+['Ensemble\nmean'],fontsize=8.4);ax.set_xlim(-.6,pos[-1]+.5)
    ax.set_ylabel('Day of year');ax.set_ylim(114,223)
    hs=[Rectangle((0,0),1,1,fc=c,ec='#5c6b75',lw=.7) for _,c,_ in sets]+[Line2D([0],[0],color=ink,ls='--',lw=.9)]
    ax.legend(hs,[s[0] for s in sets]+['CHIRPS mean'],loc='upper center',ncol=5,bbox_to_anchor=(.5,1.13),fontsize=7.6,handlelength=1.6,columnspacing=1.2)
    save(fig,'S3')
def main(out,part):
    dest=out/'figures';dest.mkdir(exist_ok=True,parents=True)
    def get(f):return pd.read_csv(out/(f+'.csv'))
    def save(fig,k):
        for ext in ['pdf','png']:fig.savefig(dest/f'Fig{k}.{ext}',bbox_inches='tight',pad_inches=.075)
        plt.close(fig)
        print(k,flush=True)
    a=get('source_dates')
    y=a[a.model=='CHIRPS'].day_mean4.values
    if part in ['all','base']:
        q=get('agreement');u=get('onset_corr')
        ann=pd.read_csv(ROOT/'annual_predictors_AMJ.csv').sort_values(['Dataset','Year'])
        ens=ann[ann.Dataset=='ENSEMBLE'][FEATURES].to_numpy();era=ann[ann.Dataset=='ERA5'][FEATURES].to_numpy()
        np.testing.assert_allclose(ens,np.mean([ann[ann.Dataset==k][FEATURES].to_numpy() for k in MODELS],axis=0),atol=1e-10)
        ys=a[a.model=='CHIRPS'].sort_values('year').day_mean4.to_numpy()
        mean_rows=[[np.corrcoef(ens[:,j],era[:,j])[0,1] for j in range(7)],[np.corrcoef(ens[:,j],ys)[0,1] for j in range(7)]]
        fig,ax=plt.subplots(2,1,figsize=(6.65,4.95),gridspec_kw={'height_ratios':[5,6]})
        for i,(data,m,ns,t) in enumerate([(q,MODELS,mnames,'Annual circulation indices against ERA5'),(u,['ERA5']+MODELS,['ERA5']+mnames,'Annual indices against CHIRPS onset day')]):
            mat=np.vstack([data.pivot(index='Model',columns='Predictor',values='r').loc[m,FEATURES].to_numpy(),mean_rows[i]])
            hmap(ax[i],mat,names,ns+['Ensemble mean'],size=9.0,sep=len(ns));label(ax[i],i,t)
        fig.subplots_adjust(hspace=.51);save(fig,3)
        fig_validation(get,save)
        mat=get('matrix');mats=[]
        for m in ['ERA5']+MODELS:
            A=np.eye(7)
            for row in mat[mat.Model==m].itertuples():
                i,j=FEATURES.index(row.X),FEATURES.index(row.Y)
                A[i,j]=A[j,i]=row.r
            mats.append(A)
        mats.append(np.mean(mats[1:],axis=0))
        fig,axs=plt.subplots(3,2,figsize=(7.8,8.35));fig.subplots_adjust(wspace=.32,hspace=.41,left=.08,right=.99,top=.96,bottom=.04)
        for i,(b,arr,nam) in enumerate(zip(axs.flat,mats,['ERA5']+mnames+['Ensemble mean'])):
            # Matrice symetrique : triangle inferieur seul, sans la diagonale.
            tri=np.where(np.tril(np.ones((7,7),dtype=bool),-1),arr,np.nan)[1:,:-1]
            hmap(b,tri,names[:-1],names[1:],v=1,size=8.6,compact=True);label(b,i,nam)
        save(fig,4)
        # Supplementary quality check: AMJ zonal-wind indices in the four RCMs.
        ob,dat,*_=load_all(ROOT/'donnees')
        fig_winds(dat,save)
        if part=='base':return
    f=get('predictions');f=f.query("Target=='NN' and Mode=='annual'")
    d=get('changes');d=d.query("Target=='NN' and Mode=='annual'")
    fig,w=plt.subplots(figsize=(7.35,3.55))
    w.plot(YEARS,y,marker='o',ms=3.8,color=ink,label='CHIRPS',zorder=5,lw=1.6)
    for k,col,mk,lab in [('RAW',rust,'s','RAW'),('Climatology','#687682',None,'Climatology'),('Nested_MLP',purple,'D','Nested MLP'),('ExtraTrees',teal,'^','Extra Trees')]:
        v=f[(f.Model=='ENSEMBLE')&(f.Period=='eval')&(f.Method==k)].sort_values('Year').Prediction
        assert len(v)==17
        w.plot(YEARS,v,marker=mk,ms=3.0,color=col,label=lab,ls='--' if k=='Climatology' else '-',lw=1.25,zorder=4 if k!='Climatology' else 3)
    w.set_xticks(YEARS[::2]);w.set_xticks(YEARS,minor=True);w.set_ylabel('Day of year');w.set_ylim(123,218);w.set_yticks([130,150,170,190,210]);linepanel(w)
    w.legend(loc='upper center',bbox_to_anchor=(.5,1.17),ncol=5,borderaxespad=0,columnspacing=1.4,handlelength=2.2)
    fig.subplots_adjust(left=.085,right=.99,top=.88,bottom=.09);save(fig,5)
    # Exact contributions to the held-out MLP estimate that departs most from its baseline in each RCM.
    fig_shap(get('shap'),y,save)
    fig_shap_all(get('shap'),save)
    fig_dates(get,y,save)
    fig_dshap(get,save)
    for model,file,k in [('Extra Trees','trees_shap','S5')]:
        v=get(file);e=v[v.Period=='eval'].groupby('Model')[FEATURES].agg(lambda z:abs(z).mean()).loc[MODELS]
        h=v[v.Period=='hist'].groupby('Model')[FEATURES].agg(lambda z:abs(z).mean()).loc[MODELS]
        means=v.groupby(['Model','Period'])[FEATURES].mean()
        diffs=[np.stack([means.loc[(m,p)]-means.loc[(m,'hist')] for m in MODELS]) for p in periods]
        mxa=max(np.max(e.to_numpy()),np.max(h.to_numpy()),.01);mxd=max(max(np.max(abs(q)) for q in diffs),.01)
        fig,ax=plt.subplots(3,2,figsize=(7.7,6.5))
        sets=[(e,'Held-out EVAL, mean absolute'),(h,'HIST, mean absolute')]+[(q,t.replace('   ',' ')+' minus HIST') for q,t in zip(diffs,titles)]
        for i,(w,(vals,title)) in enumerate(zip(ax.flat,sets)):
            vv=np.asarray(vals,dtype=float)
            hmap(w,np.vstack([vv,vv.mean(0)]),names,mnames+['Ensemble mean'],v=mxa if i<2 else mxd,positive=i<2,size=7.5,sep=4,cm=None if i<2 else shapmap)
            label(w,i,title);w.title.set_fontsize(8.9)
            if i%2:w.set_yticklabels([])
        fig.subplots_adjust(hspace=.62,wspace=.07,left=.11,right=.995,top=.95,bottom=.05)
        save(fig,k)
    fig,axs=plt.subplots(2,2,figsize=(7.75,5.2),sharex=True,sharey=True)
    klist=['RAW','Nested_MLP','ExtraTrees','Ridge']
    cols=[rust,purple,teal,blue];sym=['o','s','^','D']
    r=d[d.Method.isin(klist)]
    lim=np.ceil(max(abs(r.delta))/5)*5+1.5
    for i,(w,p) in enumerate(zip(axs.flat,periods)):
        label(w,i,titles[i]);w.axvline(0,color='#677684',lw=.95,zorder=1)
        w.axhspan(-.48,.46,color='#e7eef1',zorder=0)
        for j,(k,col,marker) in enumerate(zip(klist,cols,sym)):
            vals=r[(r.Method==k)&(r.Period==p)].set_index('Model').loc[MODELS+['ENSEMBLE']].delta
            w.scatter(vals,4-np.arange(5)+(.255-.17*j),s=24,c=col,marker=marker,zorder=3,label=['RAW','Nested MLP','Extra Trees','Ridge'][j],edgecolors='white',linewidths=.35)
        w.set_yticks(np.arange(5),['Ensemble mean']+mnames[::-1]);w.grid(axis='x',color=light,linewidth=.7);w.set_axisbelow(True)
        w.set_ylim(-.5,4.55);w.set_xlim(np.floor(r.delta.min()/5)*5-1,r.delta.max()+2.1);w.xaxis.set_major_locator(MaxNLocator(nbins=6))
        if i>=2:w.set_xlabel('Change in onset day (days)')
    fig.subplots_adjust(wspace=.13,hspace=.34)
    fig.legend(*axs[0,0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,-.08),ncol=4)
    save(fig,7)
if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--out',type=Path,default=ROOT/'nouveau_calcul')
    a.add_argument('--part',choices=['base','ml','all'],default='all')
    z=a.parse_args();main(z.out,z.part)

