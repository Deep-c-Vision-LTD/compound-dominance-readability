#!/usr/bin/env python3
"""Per-subject calibration experiments for the paper
"Emotional Dominance Is Personal, Not Universal".

Reproduces: the calibration curve across the five representation families
(nearest-prototype, k=0..3), the trained-classifier corroboration (SVM
augmentation) and the 0-shot neutral-referencing control, and writes
calibration_results.json and figures/fig_calibration.png.

Self-contained: loads the same feature files as dominance_analysis.py.
"""
import os, re, math, json, time, warnings
warnings.filterwarnings('ignore')
import numpy as np
from sklearn.svm import LinearSVC
from sklearn.preprocessing import StandardScaler
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

_HERE=os.path.dirname(os.path.abspath(__file__))
FEAT=os.environ.get('MEFED_FEATURES', os.path.join(_HERE,'features'))
OUT=os.environ.get('MEFED_OUT', _HERE); os.makedirs(os.path.join(OUT,'figures'),exist_ok=True)
t0=time.time(); log=lambda m:print(f'[{time.time()-t0:5.0f}s] {m}',flush=True)
lab=lambda fn: math.ceil(int(re.search(r'_(\d+)\.jpg',fn).group(1))/5)
cls=lambda d,c: 7*(d-1)+c

fer_fn=np.load(f'{FEAT}/fer_combined_fnames.npy'); fer_X=np.load(f'{FEAT}/fer_combined_X.npy')
subj=np.load(f'{FEAT}/fer_combined_subj.npy').astype(int)
y=np.array([lab(f) for f in fer_fn]); tr=subj<=73
def align(X,fn):
    idx={f:i for i,f in enumerate(fn)}; rows=np.array([idx.get(f,-1) for f in fer_fn]); ok=rows>=0
    Xa=np.full((len(fer_fn),X.shape[1]),np.nan,np.float32); Xa[ok]=X[rows[ok]]; return Xa
AU=fer_X[:,768:803]; FER=fer_X
gX=align(np.load(f'{FEAT}/aligned_combined_X.npy')[:,:1000], np.load(f'{FEAT}/aligned_combined_fnames.npy'))
dX=align(np.load(f'{FEAT}/dino_X.npy'), np.load(f'{FEAT}/dino_fnames.npy'))
L3D=np.load(f'{FEAT}/landmarks3d.npy').astype(np.float32)
def neutral_ref(X,split_at=None):
    Xr=X.copy(); blocks=[(0,split_at),(split_at,X.shape[1])] if split_at else [(0,X.shape[1])]
    for s in np.unique(subj):
        sm=subj==s; neu=sm&(y==50)
        if neu.sum()==0: continue
        for a,b in blocks: Xr[sm,a:b]=X[sm,a:b]-X[neu,a:b].mean(0)
    return Xr

REPS=[('Action units (35)',AU),('3D landmarks (204)',L3D),('GoogLeNet (1000)',gX),
      ('DINOv2 (768)',dX),('FER-ViT+AU (803)',FER)]
PAIRS=[(a,b) for a in range(1,8) for b in range(a+1,8)]
test_subjects=sorted(set(subj[~tr])); NTEST=2; KS=[0,1,2,3]
def ci(per): per=np.array(per); n=len(per); m=per.mean(); se=per.std(ddof=1)/np.sqrt(n); return round(float(m),2),[round(float(m-1.96*se),2),round(float(m+1.96*se),2)]
def base_svm(Xs):
    b={}
    for a,bb in PAIRS:
        cA,cB=cls(a,bb),cls(bb,a); m=np.isin(y,[cA,cB])&tr
        if m.sum()>=8: b[(a,bb)]=LinearSVC(C=1.0,max_iter=2000,tol=1e-3).fit(Xs[m],(y[m]==cA).astype(int))
    return b

# (A) NCM curve per representation
log('(A) calibration curve (nearest-prototype)')
A={}
for name,M in REPS:
    M=np.nan_to_num(M); Xs=StandardScaler().fit(M[tr]).transform(M); base=base_svm(Xs)
    acc={k:{s:[] for s in test_subjects} for k in KS}
    for seed in range(10):
        rng=np.random.RandomState(seed)
        for s in test_subjects:
            hit={k:0 for k in KS}; tot={k:0 for k in KS}
            for a,bb in PAIRS:
                cA,cB=cls(a,bb),cls(bb,a)
                iA=np.where((subj==s)&(y==cA))[0]; iB=np.where((subj==s)&(y==cB))[0]
                if len(iA)<NTEST+1 or len(iB)<NTEST+1: continue
                rng.shuffle(iA); rng.shuffle(iB)
                teA,poolA=iA[:NTEST],iA[NTEST:]; teB,poolB=iB[:NTEST],iB[NTEST:]
                teX=np.vstack([Xs[teA],Xs[teB]]); teY=np.array([1]*NTEST+[0]*NTEST)
                for k in KS:
                    if k==0:
                        if (a,bb) not in base: continue
                        pred=base[(a,bb)].predict(teX)
                    else:
                        if len(poolA)<k or len(poolB)<k: continue
                        pA=Xs[poolA[:k]].mean(0); pB=Xs[poolB[:k]].mean(0)
                        pred=(((teX-pA)**2).sum(1)<((teX-pB)**2).sum(1)).astype(int)
                    hit[k]+=int((pred==teY).sum()); tot[k]+=len(teY)
            for k in KS:
                if tot[k]: acc[k][s].append(100*hit[k]/tot[k])
    A[name]={k:ci([np.mean(v) for v in acc[k].values() if v]) for k in KS}
    log(f'  {name:20s} k0 {A[name][0][0]:.1f} k1 {A[name][1][0]:.1f} k2 {A[name][2][0]:.1f} k3 {A[name][3][0]:.1f}')

# (B) SVM-augmentation, FER-ViT+AU
log('(B) SVM augmentation (FER-ViT+AU)')
M=np.nan_to_num(FER); Xs=StandardScaler().fit(M[tr]).transform(M); B={}
for k in (1,2,3):
    per={s:[] for s in test_subjects}
    for seed in range(3):
        rng=np.random.RandomState(seed)
        for s in test_subjects:
            hit=tot=0
            for a,bb in PAIRS:
                cA,cB=cls(a,bb),cls(bb,a); mtr=np.isin(y,[cA,cB])&tr
                iA=np.where((subj==s)&(y==cA))[0]; iB=np.where((subj==s)&(y==cB))[0]
                if len(iA)<NTEST+k or len(iB)<NTEST+k or mtr.sum()<8: continue
                rng.shuffle(iA); rng.shuffle(iB)
                teA,ciA=iA[:NTEST],iA[NTEST:NTEST+k]; teB,ciB=iB[:NTEST],iB[NTEST:NTEST+k]
                Xtr=np.vstack([Xs[mtr],Xs[ciA],Xs[ciB]]); ytr=np.concatenate([(y[mtr]==cA).astype(int),np.ones(k,int),np.zeros(k,int)])
                clf=LinearSVC(C=1.0,max_iter=1500,tol=1e-3).fit(Xtr,ytr)
                teX=np.vstack([Xs[teA],Xs[teB]]); teY=np.array([1]*NTEST+[0]*NTEST)
                hit+=int((clf.predict(teX)==teY).sum()); tot+=len(teY)
            if tot: per[s].append(100*hit/tot)
    m,c=ci([np.mean(v) for v in per.values() if v]); B[k]={'mean':m,'ci':c}; log(f'  k={k}: {m}')

# (C) neutral-ref 0-shot, FER-ViT+AU
log('(C) neutral-referencing 0-shot (FER-ViT+AU)')
M=np.nan_to_num(neutral_ref(FER,split_at=768)); Xs=StandardScaler().fit(M[tr]).transform(M); base=base_svm(Xs)
per={s:[] for s in test_subjects}
for seed in range(10):
    rng=np.random.RandomState(seed)
    for s in test_subjects:
        hit=tot=0
        for a,bb in PAIRS:
            cA,cB=cls(a,bb),cls(bb,a)
            iA=np.where((subj==s)&(y==cA))[0]; iB=np.where((subj==s)&(y==cB))[0]
            if len(iA)<NTEST or len(iB)<NTEST or (a,bb) not in base: continue
            rng.shuffle(iA); rng.shuffle(iB); teA,teB=iA[:NTEST],iB[:NTEST]
            teX=np.vstack([Xs[teA],Xs[teB]]); teY=np.array([1]*NTEST+[0]*NTEST)
            hit+=int((base[(a,bb)].predict(teX)==teY).sum()); tot+=len(teY)
        if tot: per[s].append(100*hit/tot)
Cm,Cc=ci([np.mean(v) for v in per.values() if v]); log(f'  neutral-ref 0-shot: {Cm} CI {Cc}')

json.dump({'ncm_curve':A,'svm_aug':B,'neutral_ref_0shot':{'mean':Cm,'ci':Cc}},
          open(f'{OUT}/calibration_results.json','w'),indent=1)

# figure
order=sorted([n for n,_ in REPS], key=lambda r:-A[r][1][0]); mk=['o','s','^','D','v']
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(figsize=(5.2,3.6))
for i,r in enumerate(order):
    ys=[A[r][k][0] for k in KS]; los=[A[r][k][1][0] for k in KS]; his=[A[r][k][1][1] for k in KS]
    ax.plot(KS,ys,marker=mk[i],lw=1.6,ms=5,label=r); ax.fill_between(KS,los,his,alpha=0.08)
ax.plot(KS,[A['FER-ViT+AU (803)'][0][0],B[1]['mean'],B[2]['mean'],B[3]['mean']],'--',color='0.45',lw=1.4,marker='x',ms=5,label='FER-ViT+AU, trained SVM')
ax.scatter([0],[Cm],marker='X',s=70,color='#c0392b',zorder=5,label='neutral-ref (0-shot)')
ax.axhline(50,ls=':',c='k',lw=0.9); ax.text(3.02,50,'chance',fontsize=7,va='center')
ax.set_xticks(KS); ax.set_xlabel('labelled calibration shots per class ($k$)')
ax.set_ylabel('two-way dominance accuracy (%)'); ax.set_ylim(45,100); ax.set_xlim(-0.15,3.5)
ax.legend(fontsize=6.8,loc='center right',frameon=False)
plt.tight_layout(); plt.savefig(f'{OUT}/figures/fig_calibration.png',dpi=300); plt.close()
log('wrote calibration_results.json and figures/fig_calibration.png')
