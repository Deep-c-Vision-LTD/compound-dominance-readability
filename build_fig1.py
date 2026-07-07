#!/usr/bin/env python3
"""Build a real-image Figure 1 from iCV-MEFED originals: two subjects, each shown as
pure-A, A-dominant compound, B-dominant compound, pure-B, so a reader can see the
directional (dominant/complementary) ordering and that appearance differs by person."""
import os, cv2, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

# build_fig1.py needs the raw iCV-MEFED face images (not redistributed here).
# Point MEFED_FIG1_SRC at a folder of extracted Sample_<subj>_<idx>.jpg images.
_HERE = os.path.dirname(os.path.abspath(__file__))
TMP = os.environ.get('MEFED_FIG1_SRC', os.path.expanduser('~/Downloads/mefed_fig1_tmp'))
OUT = os.environ.get('MEFED_OUT', _HERE)
cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

def facecrop(path, size=360):
    img = cv2.imread(path); img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    faces = cascade.detectMultiScale(g, 1.2, 5, minSize=(300, 300))
    if len(faces):
        x, y, w, h = sorted(faces, key=lambda f: -f[2]*f[3])[0]
        m = int(0.35*w)
        x0, y0 = max(0, x-m), max(0, y-int(0.5*m))
        x1, y1 = min(img.shape[1], x+w+m), min(img.shape[0], y+h+m)
        crop = img[y0:y1, x0:x1]
    else:  # fallback: upper-center square
        H, W = img.shape[:2]; s = int(min(H, W)*0.6)
        cx, cy = W//2, int(H*0.38)
        crop = img[max(0, cy-s//2):cy+s//2, max(0, cx-s//2):cx+s//2]
    h, w = crop.shape[:2]; s = min(h, w)
    crop = crop[(h-s)//2:(h-s)//2+s, (w-s)//2:(w-s)//2+s]
    return cv2.resize(crop, (size, size))

# columns: pure Happy, Happy-dom-Surprise, Surprise-dom-Happy, pure Surprise
cols = [('165', 'Happy'), ('175', 'Happily\nsurprised'),
        ('235', 'Surprisedly\nhappy'), ('245', 'Surprise')]
subj_labels = ['Subject A', 'Subject B']
subjects = ['003', '020']

fig, axes = plt.subplots(2, 4, figsize=(7.1, 4.15))
plt.subplots_adjust(left=0.06, right=0.995, top=0.86, bottom=0.10, wspace=0.06, hspace=0.06)
BLUE, ORANGE, RED = '#5b8def', '#e8a33d', '#c0392b'
for r, subj in enumerate(subjects):
    for c, (idx, lab) in enumerate(cols):
        ax = axes[r, c]
        im = facecrop(f'{TMP}/Sample_{subj}_{idx}.jpg')
        ax.imshow(im); ax.set_xticks([]); ax.set_yticks([])
        # frame the two directional-compound columns
        edge = ORANGE if c == 1 else (BLUE if c == 2 else '#cccccc')
        lw = 3.0 if c in (1, 2) else 1.0
        for sp in ax.spines.values():
            sp.set_edgecolor(edge); sp.set_linewidth(lw)
        if r == 0:
            ax.set_title(lab, fontsize=9,
                         fontweight='bold' if c in (1, 2) else 'normal',
                         color=(RED if c in (1, 2) else '#333'), pad=4)
        if c == 0:
            ax.set_ylabel(subj_labels[r], fontsize=9.5, fontweight='bold')

# banner across the two middle columns
fig.text(0.5, 0.955, 'Same two emotions, opposite ordering  ⇒  two distinct classes',
         ha='center', fontsize=9.5, color=RED, fontweight='bold')
fig.text(0.5, 0.028,
         'Dominant emotion is boxed; the two middle columns swap dominant and complementary. '
         'Appearance also differs across subjects.',
         ha='center', fontsize=7.6, style='italic', color='#333')
fig.savefig(f'{OUT}/fig1_faces.png', dpi=200, bbox_inches='tight')
print('wrote fig1_faces.png')
