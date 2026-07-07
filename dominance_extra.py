#!/usr/bin/env python3
"""
Additional, genuine analyses that deepen the paper (no fabricated data):
 (1) t-SNE of two directional-pair problems, coloured by subject and by dominance,
     visualising that the structure is identity, not ordering (the leakage mechanism);
 (2) a learning curve: honest accuracy vs number of training subjects;
 (3) a 10-representation x 21-pair honest-accuracy heatmap;
 (4) capacity-vs-leakage relationship + bootstrap 95% CIs for the battery.
Saves extra_results.json and figures fig5..fig8.
"""
import os, re, math, json, warnings, time
import numpy as np
from sklearn.svm import LinearSVC, SVC
from sklearn.preprocessing import StandardScaler
from sklearn.manifold import TSNE
from scipy.stats import spearmanr
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
warnings.filterwarnings('ignore')

_HERE = os.path.dirname(os.path.abspath(__file__))
FEAT = os.environ.get('MEFED_FEATURES', os.path.join(_HERE, 'features'))
OUT  = os.environ.get('MEFED_OUT', _HERE)
RNG  = np.random.RandomState(0)
EMO  = ['Angry','Contempt','Disgust','Fear','Happy','Sad','Surprise']
t0=time.time()
def log(m): print(f'[{time.time()-t0:5.0f}s] {m}', flush=True)
def lab(fn): return math.ceil(int(re.search(r'_(\d+)\.jpg',fn).group(1))/5)
def cls(d,c): return 7*(d-1)+c

fer_fn = np.load(f'{FEAT}/fer_combined_fnames.npy')
FER    = np.load(f'{FEAT}/fer_combined_X.npy')
AU     = FER[:,768:803]
subj   = np.load(f'{FEAT}/fer_combined_subj.npy').astype(int)
y      = np.array([lab(f) for f in fer_fn])
tr_mask= subj<=73
pairs  = [(a,b) for a in range(1,8) for b in range(a+1,8)]
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,
                     'savefig.dpi':300,'savefig.bbox':'tight'})
BLUE,RED,ORANGE,GREY='#2c6fbb','#c0392b','#e8a33d','#7f8c8d'

def align(X, fnames):
    idx={f:i for i,f in enumerate(fnames)}; rows=np.array([idx.get(f,-1) for f in fer_fn])
    ok=rows>=0; Xa=np.full((len(fer_fn),X.shape[1]),np.nan,np.float32); Xa[ok]=X[rows[ok]]
    return np.nan_to_num(Xa), ok
gX,gok = align(np.load(f'{FEAT}/aligned_combined_X.npy')[:,:1000], np.load(f'{FEAT}/aligned_combined_fnames.npy'))
dX,dok = align(np.load(f'{FEAT}/dino_X.npy'), np.load(f'{FEAT}/dino_fnames.npy'))
L3D    = np.nan_to_num(np.load(f'{FEAT}/landmarks3d.npy').astype(np.float32))
def neutral_ref(X, split_at=768):
    Xr=X.copy()
    for s in np.unique(subj):
        sm=subj==s; neu=sm&(y==50)
        if neu.sum()==0: continue
        for a,b in [(0,split_at),(split_at,X.shape[1])]:
            Xr[sm,a:b]=X[sm,a:b]-X[neu,a:b].mean(0)
    return Xr
FERnr=neutral_ref(FER)

REPS=[('Action units',AU,'linear'),('3D landmarks',L3D,'linear'),
      ('GoogLeNet',gX,'linear'),('DINOv2',dX,'linear'),('DINOv2 RBF',dX,'rbf'),
      ('DINOv2+AU',np.concatenate([dX,AU],1),'linear'),('FER-ViT+AU',FER,'linear'),
      ('FER-ViT+AU RBF',FER,'rbf'),('neutral-ref',FERnr,'linear'),('neutral-ref RBF',FERnr,'rbf')]

def perpair_acc(X, clf='linear', tr=None, te=None):
    accs=[]
    for a,b in pairs:
        cA,cB=cls(a,b),cls(b,a); m=np.isin(y,[cA,cB]); lblc=(y==cA)
        trm=(tr if tr is not None else tr_mask)&m; tem=(te if te is not None else ~tr_mask)&m
        if trm.sum()<8 or tem.sum()<4: accs.append(np.nan); continue
        sc=StandardScaler().fit(X[trm])
        mdl=LinearSVC(C=1,max_iter=8000) if clf=='linear' else SVC(C=1,kernel='rbf',gamma='scale')
        mdl.fit(sc.transform(X[trm]),lblc[trm])
        accs.append((mdl.predict(sc.transform(X[tem]))==lblc[tem]).mean()*100)
    return np.array(accs)

# ---- (3) heatmap matrix + (4) bootstrap CIs -------------------------------------
log('per-pair for all reps...')
M=np.vstack([perpair_acc(X,clf) for _,X,clf in REPS])   # 10 x 21
rep_names=[n for n,_,_ in REPS]
def boot_ci(v,n=2000):
    v=v[~np.isnan(v)]; bs=[np.mean(RNG.choice(v,len(v),replace=True)) for _ in range(n)]
    return float(np.percentile(bs,2.5)), float(np.percentile(bs,97.5))
cis=[boot_ci(M[i]) for i in range(len(REPS))]
for n,ci in zip(rep_names,cis): log(f'  {n:16s} 95% CI [{ci[0]:.1f}, {ci[1]:.1f}]')

# ---- (2) learning curve (FER-ViT+AU) --------------------------------------------
log('learning curve...')
train_subj=np.unique(subj[tr_mask]); counts=[8,16,32,48,64]; reps_lc=4
lc_mean=[]; lc_sd=[]
for nsub in counts:
    vals=[]
    for r in range(reps_lc):
        pick=set(RNG.choice(train_subj, min(nsub,len(train_subj)), replace=False))
        trm=np.isin(subj,list(pick))
        vals.append(np.nanmean(perpair_acc(FER,'linear',tr=trm,te=~tr_mask)))
    lc_mean.append(np.mean(vals)); lc_sd.append(np.std(vals))
    log(f'  n_subj={nsub:2d} -> {np.mean(vals):.1f}%')

# ---- (1) t-SNE for two pairs ----------------------------------------------------
log('t-SNE...')
tsne_pairs=[(3,4),(2,6)]   # Disgust/Fear (best) , Contempt/Sad (worst)
tsne_data=[]
for a,b in tsne_pairs:
    cA,cB=cls(a,b),cls(b,a); m=np.isin(y,[cA,cB])
    Xs=StandardScaler().fit_transform(FER[m]); ss=subj[m]; dom=(y[m]==cA)
    Z=TSNE(n_components=2,init='pca',perplexity=30,random_state=0).fit_transform(Xs)
    tsne_data.append((f'{EMO[a-1]}/{EMO[b-1]}', Z, ss, dom))

# ---- capacity vs leakage (from results.json) ------------------------------------
R=json.load(open(f'{OUT}/results.json')); bat=R['battery']
mixed=np.array([x['leaky'] for x in bat]); gap=np.array([x['gap'] for x in bat])
honest=np.array([x['honest'] for x in bat]); dim=np.array([x['dim'] for x in bat])
rho_cap,p_cap=spearmanr(mixed,gap)
log(f'Spearman(mixed accuracy, gap) = {rho_cap:+.2f} (p={p_cap:.3f})')

json.dump(dict(rep_names=rep_names, perpair_matrix=M.tolist(), boot_ci=cis,
               lc_counts=counts, lc_mean=lc_mean, lc_sd=lc_sd,
               spearman_cap=[float(rho_cap),float(p_cap)]),
          open(f'{OUT}/extra_results.json','w'), indent=2)

# ================================ FIGURES ========================================
# Fig 5: t-SNE (2 pairs x [by subject | by dominance])
fig,axes=plt.subplots(2,2,figsize=(7.0,6.4))
for r,(name,Z,ss,dom) in enumerate(tsne_data):
    ax=axes[r,0]
    uniq=np.unique(ss); cmap=plt.cm.tab20(np.linspace(0,1,len(uniq)))
    for c,s in zip(cmap,uniq): ax.scatter(*Z[ss==s].T,s=7,color=c,alpha=0.8,linewidths=0)
    ax.set_title(f'{name}: coloured by SUBJECT',fontsize=9); ax.set_xticks([]); ax.set_yticks([])
    ax.set_ylabel(name,fontsize=9,fontweight='bold')
    ax2=axes[r,1]
    ax2.scatter(*Z[dom].T,s=7,color=ORANGE,alpha=0.7,linewidths=0,label='A dominant')
    ax2.scatter(*Z[~dom].T,s=7,color=BLUE,alpha=0.7,linewidths=0,label='B dominant')
    ax2.set_title(f'{name}: coloured by DOMINANCE',fontsize=9); ax2.set_xticks([]); ax2.set_yticks([])
    if r==0: ax2.legend(fontsize=7,loc='upper right',framealpha=0.9)
fig.suptitle('Structure is identity, not ordering: tight per-subject clusters (left) '
             'each mix both dominance labels (right)',fontsize=9.5,y=1.0)
fig.tight_layout(); fig.savefig(f'{OUT}/fig5_tsne.png'); plt.close(fig)

# Fig 6: learning curve
fig,ax=plt.subplots(figsize=(3.4,3.0))
ax.errorbar(counts,lc_mean,yerr=lc_sd,fmt='-o',color=BLUE,capsize=3)
ax.axhline(50,ls='--',color=GREY); ax.text(counts[-1],50.4,'chance',color=GREY,fontsize=8,ha='right')
ax.set_xlabel('number of training subjects'); ax.set_ylabel('honest accuracy (%)')
ax.set_ylim(46,56); ax.set_title('More subjects do not help',fontsize=9.5)
fig.savefig(f'{OUT}/fig6_learning.png'); plt.close(fig)

# Fig 7: heatmap 10 reps x 21 pairs
order=np.argsort(-np.nanmean(M,0)); pair_names=[f'{EMO[a-1][:3]}/{EMO[b-1][:3]}' for a,b in pairs]
fig,ax=plt.subplots(figsize=(7.0,3.8))
im=ax.imshow(M[:,order],cmap='RdBu_r',vmin=40,vmax=60,aspect='auto')
ax.set_xticks(range(21)); ax.set_xticklabels([pair_names[i] for i in order],rotation=90,fontsize=6)
ax.set_yticks(range(len(rep_names))); ax.set_yticklabels(rep_names,fontsize=7.5)
cb=fig.colorbar(im,ax=ax,fraction=0.025,pad=0.01); cb.set_label('honest acc (%)',fontsize=8)
ax.set_title('Honest two-way accuracy: every representation, every pair, near chance (white=50%)',fontsize=8.5)
fig.savefig(f'{OUT}/fig7_heatmap.png'); plt.close(fig)

# Fig 8: capacity vs leakage
fig,ax=plt.subplots(figsize=(3.4,3.0))
ax.scatter(mixed,gap,color=RED,s=28)
ax.set_xlabel('sample-mixed accuracy (%)'); ax.set_ylabel('leakage gap $\\Delta$ (pts)')
ax.set_title(f'Leakage grows with capacity\nSpearman $\\rho$={rho_cap:+.2f}',fontsize=9)
fig.savefig(f'{OUT}/fig8_capacity.png'); plt.close(fig)

log('DONE. figures: '+', '.join(f for f in os.listdir(OUT) if f.startswith('fig5') or f.startswith('fig6') or f.startswith('fig7') or f.startswith('fig8')))
