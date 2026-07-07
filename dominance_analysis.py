#!/usr/bin/env python3
"""
Master, fully reproducible analysis for the paper:
"Is emotional dominance encoded in the face? Reading the dominant/complementary
ordering of compound expressions does not survive across identities."

iCV-MEFED uniquely provides DIRECTIONAL compound pairs: class(a-dom-b) is a
distinct label from class(b-dom-a). We ask a single, sharp question: given a
compound expression built from emotions {a,b}, can a classifier read WHICH of
the two dominates -- and does that ability survive when the test subjects were
never seen in training?

Outputs everything the manuscript cites to results.json (nothing is hand-typed
into the paper). Run:  /usr/bin/python3 dominance_analysis.py
"""
import os, re, math, json, warnings, time
import numpy as np, pandas as pd
from sklearn.svm import LinearSVC, SVC
from sklearn.preprocessing import StandardScaler
from scipy.optimize import nnls
from scipy.stats import ttest_1samp
warnings.filterwarnings('ignore')

_HERE = os.path.dirname(os.path.abspath(__file__))
FEAT = os.environ.get('MEFED_FEATURES', os.path.join(_HERE, 'features'))
OUT  = os.environ.get('MEFED_OUT', _HERE)
os.makedirs(OUT, exist_ok=True)
RNG  = np.random.RandomState(0)
EMO  = ['Angry','Contempt','Disgust','Fear','Happy','Sad','Surprise']

def lab(fn):  return math.ceil(int(re.search(r'_(\d+)\.jpg', fn).group(1)) / 5)   # class 1..50
def cls(dom, comp): return 7*(dom-1) + comp                                        # dominant `dom`, complementary `comp`
def rl(p):
    with open(p) as f: return [l.strip() for l in f if l.strip()]

t0 = time.time()
def log(m): print(f'[{time.time()-t0:5.0f}s] {m}', flush=True)

# ------------------------------------------------------------------ master table
# FER+AU is the reference ordering; y and subject id are derived from filenames.
fer_fn   = np.load(f'{FEAT}/fer_combined_fnames.npy')
fer_X    = np.load(f'{FEAT}/fer_combined_X.npy')         # [768 FER-ViT | 35 AU]
subj     = np.load(f'{FEAT}/fer_combined_subj.npy').astype(int)
y        = np.array([lab(f) for f in fer_fn])
tr_mask  = subj <= 73                                    # official Train(<=73) / Val(>73) subject split
log(f'master: {len(fer_fn)} samples, {tr_mask.sum()} train / {(~tr_mask).sum()} val rows; '
    f'{len(np.unique(subj[tr_mask]))} train subj / {len(np.unique(subj[~tr_mask]))} val subj')

def align(X, fnames):
    """Reorder feature matrix X (rows keyed by fnames) onto the master fer_fn order."""
    idx = {f: i for i, f in enumerate(fnames)}
    rows = np.array([idx.get(f, -1) for f in fer_fn])
    ok = rows >= 0
    Xa = np.full((len(fer_fn), X.shape[1]), np.nan, dtype=np.float32)
    Xa[ok] = X[rows[ok]]
    return Xa, ok

# ------------------------------------------------------------------ representations
AU   = fer_X[:, 768:803]                                  # 35-d action-unit block
FER  = fer_X                                              # 803-d FER-ViT + AU
gX, gok = align(np.load(f'{FEAT}/aligned_combined_X.npy')[:, :1000],
                np.load(f'{FEAT}/aligned_combined_fnames.npy'))            # GoogLeNet 1000-d
dX, dok = align(np.load(f'{FEAT}/dino_X.npy'), np.load(f'{FEAT}/dino_fnames.npy'))  # DINOv2 768-d
L3D = np.load(f'{FEAT}/landmarks3d.npy').astype(np.float32)               # 3D landmarks 204-d (fer-aligned)
log(f'coverage: GoogLeNet {gok.mean():.3f}, DINOv2 {dok.mean():.3f}, landmarks {L3D.shape}')

def neutral_ref(X, split_at=None):
    """Subtract each subject's mean neutral (class 50) vector; per-modality if split_at given."""
    Xr = X.copy()
    blocks = [(0, split_at), (split_at, X.shape[1])] if split_at else [(0, X.shape[1])]
    for s in np.unique(subj):
        sm = subj == s
        neu = sm & (y == 50)
        if neu.sum() == 0: continue
        for a, b in blocks:
            Xr[sm, a:b] = X[sm, a:b] - X[neu, a:b].mean(0)
    return Xr

FER_nr = neutral_ref(FER, split_at=768)

# ------------------------------------------------------------------ 2-way dominance task
pairs = [(a, b) for a in range(1, 8) for b in range(a+1, 8)]   # 21 unordered emotion pairs

def two_way(X, mask_valid, protocol, clf='linear', seed=0):
    """Mean 2-way dominance-direction accuracy over the 21 pairs, + per-pair list + test sizes."""
    accs, ntest = [], []
    rs = np.random.RandomState(seed)
    for a, b in pairs:
        cA, cB = cls(a, b), cls(b, a)                 # a-dom-b  vs  b-dom-a
        m = np.isin(y, [cA, cB]) & mask_valid
        if not m.any(): continue
        lbl = (y == cA)
        if protocol == 'subject':
            tr, te = m & tr_mask, m & (~tr_mask)
        else:  # sample-mixed (leaky): random 70/30 ignoring subject identity
            idx = np.where(m)[0]; rs.shuffle(idx)
            cut = int(0.7*len(idx))
            tr = np.zeros(len(y), bool); te = np.zeros(len(y), bool)
            tr[idx[:cut]] = True; te[idx[cut:]] = True
        if tr.sum() < 8 or te.sum() < 4: continue
        sc = StandardScaler().fit(X[tr])
        model = (LinearSVC(C=1.0, max_iter=10000) if clf == 'linear'
                 else SVC(C=1.0, kernel='rbf', gamma='scale'))
        model.fit(sc.transform(X[tr]), lbl[tr])
        acc = (model.predict(sc.transform(X[te])) == lbl[te]).mean()*100
        accs.append(acc); ntest.append(int(te.sum()))
    return accs, ntest

REPS = [
    ('Action units (35)',            AU,     np.ones(len(y), bool), 'linear'),
    ('GoogLeNet / ImageNet (1000)',  gX,     gok,                   'linear'),
    ('FER-ViT + AU (803)',           FER,    np.ones(len(y), bool), 'linear'),
    ('FER-ViT + AU (803), RBF',      FER,    np.ones(len(y), bool), 'rbf'),
    ('FER-ViT + AU, neutral-ref',    FER_nr, np.ones(len(y), bool), 'linear'),
    ('FER-ViT + AU, neutral-ref RBF',FER_nr, np.ones(len(y), bool), 'rbf'),
    ('3D landmarks (204)',           L3D,    np.ones(len(y), bool), 'linear'),
    ('DINOv2 foundation (768)',      dX,     dok,                   'linear'),
    ('DINOv2 foundation (768), RBF', dX,     dok,                   'rbf'),
    ('DINOv2 + AU (803)',            np.concatenate([dX, AU], 1), dok, 'linear'),
]

battery = []
for name, X, mv, clf in REPS:
    Xc = np.nan_to_num(X)
    hon, nte = two_way(Xc, mv, 'subject', clf)
    lky, _   = two_way(Xc, mv, 'mixed',   clf)
    hon, lky = np.array(hon), np.array(lky)
    t, p = ttest_1samp(hon, 50.0)
    battery.append(dict(name=name, dim=int(X.shape[1]),
                        honest=float(hon.mean()), honest_sd=float(hon.std()),
                        honest_lo=float(hon.min()), honest_hi=float(hon.max()),
                        leaky=float(lky.mean()), gap=float(lky.mean()-hon.mean()),
                        t_vs_chance=float(t), p_vs_chance=float(p)))
    log(f'{name:34s} honest {hon.mean():5.1f}%  leaky {lky.mean():5.1f}%  '
        f'gap {lky.mean()-hon.mean():5.1f}  (p_vs_50={p:.2f})')

# ------------------------------------------------------------------ per-pair (FER+AU honest) + AU group signature
hon_pp, nte_pp = two_way(FER, np.ones(len(y), bool), 'subject', 'linear')
perpair = [dict(pair=f'{EMO[a-1]}/{EMO[b-1]}', acc=float(ac), ntest=int(n))
           for (a, b), ac, n in zip(pairs, hon_pp, nte_pp)]

# AU intensity (AU*_r) group-mean signature: does the mean profile move toward the dominant emotion?
dtr = pd.read_csv(f'{FEAT}/training.csv');  dtr.columns=[c.strip() for c in dtr.columns]
dvl = pd.read_csv(f'{FEAT}/validation.csv');dvl.columns=[c.strip() for c in dvl.columns]
dfc = pd.concat([dtr, dvl], ignore_index=True)
fns = np.array(rl(f'{FEAT}/train_filenames.txt') + rl(f'{FEAT}/val_filenames.txt'))
yc  = np.array([lab(f) for f in fns]); k = yc <= 50
dfc = dfc[k].reset_index(drop=True); yc = yc[k]
AUr = dfc[[c for c in dfc.columns if re.fullmatch(r'AU\d+_r', c)]].values.astype(np.float32)
AUrnames = [c.replace('_r','') for c in dfc.columns if re.fullmatch(r'AU\d+_r', c)]
def prof(c): return AUr[yc == c].mean(0)
pure = [prof(cls(e, e)) for e in range(1, 8)]
cos = lambda u, v: float(np.dot(u, v)/(np.linalg.norm(u)*np.linalg.norm(v)+1e-9))
dcos, al, be, audom = [], [], [], np.zeros(len(AUrnames))
for a, b in pairs:
    Pab, Pba = prof(cls(a, b)), prof(cls(b, a))
    dcos.append(cos(Pab-Pba, pure[a-1]-pure[b-1]))
    coef, _ = nnls(np.vstack([pure[a-1], pure[b-1]]).T, Pab); al.append(coef[0]); be.append(coef[1])
    audom += np.abs(Pab-Pba)
dcos = np.array(dcos)
au_sig = dict(dir_cos_mean=float(dcos.mean()), dir_cos_sd=float(dcos.std()),
              dir_cos_pos=int((dcos > 0).sum()), n_pairs=len(pairs),
              alpha=float(np.mean(al)), beta=float(np.mean(be)),
              alpha_gt_beta=int(np.sum(np.array(al) > np.array(be))),
              top_au=[AUrnames[i] for i in np.argsort(-audom)[:5]])
log(f'AU group signature: dir-cos {dcos.mean():+.2f} ({(dcos>0).sum()}/21 pos), '
    f'alpha {np.mean(al):.2f} beta {np.mean(be):.2f}')

# ------------------------------------------------------------------ permutation null (FER+AU honest)
def perm_null(X, n=200):
    base, _ = two_way(X, np.ones(len(y), bool), 'subject', 'linear')
    base = np.mean(base)
    null = []
    yp = y.copy()
    for i in range(n):
        # permute dominance label within each pair's samples, keeping class identity structure
        ys = y.copy()
        for a, b in pairs:
            cA, cB = cls(a, b), cls(b, a)
            m = np.isin(y, [cA, cB])
            vals = ys[m].copy(); RNG.shuffle(vals); ys[m] = vals
        accs = []
        for a, b in pairs:
            cA, cB = cls(a, b), cls(b, a)
            m = np.isin(y, [cA, cB]); tr, te = m & tr_mask, m & ~tr_mask
            if tr.sum() < 8 or te.sum() < 4: continue
            sc = StandardScaler().fit(X[tr]); lbl = (ys == cA)
            mdl = LinearSVC(C=1.0, max_iter=5000).fit(sc.transform(X[tr]), lbl[tr])
            accs.append((mdl.predict(sc.transform(X[te])) == lbl[te]).mean()*100)
        null.append(np.mean(accs))
    null = np.array(null)
    return dict(observed=float(base), null_mean=float(null.mean()), null_sd=float(null.std()),
                p_ge_observed=float((null >= base).mean()))
log('running permutation null (200 shuffles)...')
perm = perm_null(np.nan_to_num(FER), n=200)
log(f'permutation: observed {perm["observed"]:.1f}%  null {perm["null_mean"]:.1f}+/-{perm["null_sd"]:.1f}  '
    f'p(null>=obs)={perm["p_ge_observed"]:.2f}')

# ------------------------------------------------------------------ headline numbers
honest_all = np.mean([b['honest'] for b in battery])
main = next(b for b in battery if b['name'] == 'FER-ViT + AU (803)')
results = dict(
    n_samples=int(len(fer_fn)), n_train_subj=int(len(np.unique(subj[tr_mask]))),
    n_val_subj=int(len(np.unique(subj[~tr_mask]))),
    headline=dict(honest_mean_over_reps=float(honest_all),
                  main_honest=main['honest'], main_leaky=main['leaky'],
                  main_gap=main['gap']),
    battery=battery, perpair=perpair, au_signature=au_sig, permutation=perm)
with open(f'{OUT}/results.json', 'w') as f: json.dump(results, f, indent=2)
log(f'wrote {OUT}/results.json')
log('DONE.')
