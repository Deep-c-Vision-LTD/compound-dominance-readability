#!/usr/bin/env python3
"""Subject-level statistics over twenty random subject-disjoint partitions, for
the paper "Emotional Dominance Is Personal, Not Universal". Reproduces the honest
diagnosis number for the strongest representation (FER-ViT+AU): the two-way
dominance accuracy with the held-out SUBJECT as the unit of analysis. Writes
repeated_splits.json. Self-contained (same feature files as dominance_analysis.py)."""
import os, re, math, json, time, warnings
warnings.filterwarnings('ignore')
import numpy as np
from sklearn.svm import LinearSVC
from sklearn.preprocessing import StandardScaler
_HERE=os.path.dirname(os.path.abspath(__file__)); FEAT=os.environ.get('MEFED_FEATURES',os.path.join(_HERE,'features'))
t0=time.time(); log=lambda m:print(f'[{time.time()-t0:5.0f}s] {m}',flush=True)
lab=lambda fn: math.ceil(int(re.search(r'_(\d+)\.jpg',fn).group(1))/5); cls=lambda d,c:7*(d-1)+c
fer_fn=np.load(f'{FEAT}/fer_combined_fnames.npy'); FER=np.load(f'{FEAT}/fer_combined_X.npy')
subj=np.load(f'{FEAT}/fer_combined_subj.npy').astype(int); y=np.array([lab(f) for f in fer_fn])
PAIRS=[(a,b) for a in range(1,8) for b in range(a+1,8)]; subjects=np.array(sorted(set(subj)))
NSPLIT=20; NTR=64; SEED=0
def evaluate(tr_s,te_s):
    trm=np.isin(subj,list(tr_s)); tem=np.isin(subj,list(te_s)); hit={s:0 for s in te_s}; tot={s:0 for s in te_s}; pair=[]
    for a,b in PAIRS:
        cA,cB=cls(a,b),cls(b,a); m=np.isin(y,[cA,cB]); tr,te=m&trm,m&tem
        if tr.sum()<8 or te.sum()<4: continue
        sc=StandardScaler().fit(FER[tr]); clf=LinearSVC(C=1.0,max_iter=2000,tol=1e-3).fit(sc.transform(FER[tr]),(y[tr]==cA).astype(int))
        ok=(clf.predict(sc.transform(FER[te]))==(y[te]==cA).astype(int)); pair.append(ok.mean()*100)
        for s in np.unique(subj[te]):
            sel=subj[te]==s; hit[s]+=int(ok[sel].sum()); tot[s]+=int(sel.sum())
    return np.mean(pair), {s:(hit[s],tot[s]) for s in te_s if tot[s]>0}
rng=np.random.RandomState(SEED); split_means=[]; sh={s:0 for s in subjects}; st={s:0 for s in subjects}
for i in range(NSPLIT):
    perm=rng.permutation(subjects); tr_s,te_s=set(perm[:NTR]),set(perm[NTR:])
    pm,raw=evaluate(tr_s,te_s); split_means.append(pm)
    for s,(h,t) in raw.items(): sh[s]+=h; st[s]+=t
    log(f'split {i+1:2d}/{NSPLIT}: {pm:.2f}')
per=np.array([100*sh[s]/st[s] for s in subjects if st[s]>0]); n=len(per); m=per.mean(); se=per.std(ddof=1)/np.sqrt(n)
ci=[round(float(m-1.96*se),2),round(float(m+1.96*se),2)]
out={'representation':'FER-ViT+AU','n_splits':NSPLIT,'split_mean':round(float(np.mean(split_means)),2),
     'split_sd':round(float(np.std(split_means,ddof=1)),2),'subject_level_mean':round(float(m),2),'subject_level_ci95':ci,'n_subjects':int(n)}
json.dump(out,open(os.path.join(_HERE,'repeated_splits.json'),'w'),indent=1)
log(f"DONE: split-mean {out['split_mean']}+-{out['split_sd']}, subject-level {out['subject_level_mean']} CI {ci}")
