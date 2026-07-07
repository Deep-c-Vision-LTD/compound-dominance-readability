#!/usr/bin/env python3
"""Generate the four manuscript figures from results.json. No data are invented:
every value plotted is read from the analysis output."""
import os, json, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

OUT = os.environ.get('MEFED_OUT', os.path.dirname(os.path.abspath(__file__)))
R = json.load(open(f'{OUT}/results.json'))
plt.rcParams.update({'font.size': 9, 'font.family': 'DejaVu Sans', 'axes.spines.top': False,
                     'axes.spines.right': False, 'savefig.dpi': 200, 'savefig.bbox': 'tight'})
BLUE, RED, GREY, GREEN = '#2c6fbb', '#c0392b', '#7f8c8d', '#27ae60'

# ---------------------------------------------------------------- Fig 1: directional-pair schematic
# Accurate composition-bar diagram (no cartoon faces): a compound label is an ordered
# (dominant, complementary) pair, so swapping the order yields a DISTINCT class.
fig, ax = plt.subplots(figsize=(6.6, 2.6)); ax.axis('off')
ax.set_xlim(0, 10); ax.set_ylim(0, 4)
HAP, SUR = '#e8a33d', '#5b8def'
def compbar(x0, y0, w, frac_dom, cdom, ccomp, dom_name, comp_name, title):
    ax.add_patch(plt.Rectangle((x0, y0), w*frac_dom, 0.55, color=cdom, ec='#333', lw=1))
    ax.add_patch(plt.Rectangle((x0+w*frac_dom, y0), w*(1-frac_dom), 0.55, color=ccomp, ec='#333', lw=1))
    ax.text(x0+w*frac_dom/2, y0+0.27, f'{dom_name}\n(dominant)', ha='center', va='center', fontsize=7.5)
    ax.text(x0+w*frac_dom+w*(1-frac_dom)/2, y0+0.27, f'{comp_name}\n(compl.)', ha='center', va='center', fontsize=7.5)
    ax.text(x0+w/2, y0+0.85, title, ha='center', fontsize=9.5, fontweight='bold')
compbar(0.5, 2.5, 4.2, 0.6, HAP, SUR, 'Happy', 'Surprise', 'Happily surprised   (class $c$)')
compbar(5.3, 2.5, 4.2, 0.6, SUR, HAP, 'Surprise', 'Happy', 'Surprisedly happy   (class $c\'$)')
ax.text(5.0, 1.5, 'Same two emotions, opposite ordering $\\Rightarrow$ two distinct labels in iCV-MEFED',
        ha='center', color=RED, fontsize=9)
ax.text(5.0, 0.7, 'The paper asks: can a classifier read WHICH emotion dominates,',
        ha='center', fontsize=8, style='italic', color='#333')
ax.text(5.0, 0.35, 'and does that ability survive across unseen subjects?',
        ha='center', fontsize=8, style='italic', color='#333')
fig.savefig(f'{OUT}/fig1_directional.png'); plt.close(fig)

# ---------------------------------------------------------------- Fig 2: leaky vs honest crossover (main rep)
m = next(b for b in R['battery'] if b['name'] == 'FER-ViT + AU (803)')
fig, ax = plt.subplots(figsize=(3.4, 3.2))
xs = [0, 1]
ax.plot(xs, [m['leaky'], m['honest']], '-o', color=RED, lw=2, ms=7)
ax.axhline(50, ls='--', color=GREY, lw=1); ax.text(1.02, 50.6, 'chance', color=GREY, fontsize=8)
ax.annotate(f"{m['leaky']:.1f}%", (0, m['leaky']), textcoords='offset points', xytext=(-4, 8),
            ha='center', color=RED, fontweight='bold')
ax.annotate(f"{m['honest']:.1f}%", (1, m['honest']), textcoords='offset points', xytext=(0, -14),
            ha='center', color=RED, fontweight='bold')
ax.annotate('', xy=(0.5, m['honest']), xytext=(0.5, m['leaky']),
            arrowprops=dict(arrowstyle='<->', color='#333'))
ax.text(0.55, (m['leaky']+m['honest'])/2, f"{m['gap']:.0f} pts\ndrop", fontsize=8.5)
ax.set_xticks(xs); ax.set_xticklabels(['Sample-mixed\n(subjects shared)', 'Subject-independent\n(honest)'])
ax.set_ylabel('2-way dominance accuracy (%)'); ax.set_ylim(45, m['leaky']+10); ax.set_xlim(-0.35, 1.35)
ax.set_title('The same task, two protocols', fontsize=9.5)
fig.savefig(f'{OUT}/fig2_crossover.png'); plt.close(fig)

# ---------------------------------------------------------------- Fig 3: ten-representation forest plot (honest)
b = R['battery']
names = [x['name'] for x in b]; hon = [x['honest'] for x in b]
lo = [x['honest'] - x['honest_sd'] for x in b]; hi = [x['honest'] + x['honest_sd'] for x in b]
yy = np.arange(len(b))[::-1]
fig, ax = plt.subplots(figsize=(6.6, 4.0))
ax.axvspan(48, 52, color=GREY, alpha=0.12)
ax.axvline(50, ls='--', color=GREY, lw=1)
for i, y in enumerate(yy):
    ax.plot([lo[i], hi[i]], [y, y], color=BLUE, lw=1.4)
    ax.plot(hon[i], y, 'o', color=BLUE, ms=6)
    ax.text(hi[i]+0.6, y, f'{hon[i]:.1f}%', va='center', fontsize=8, color='#333')
ax.set_yticks(yy); ax.set_yticklabels(names, fontsize=8)
ax.set_xlabel('Subject-independent 2-way dominance accuracy (%)   (chance = 50%)')
ax.set_xlim(42, 60); ax.set_title('No representation reads dominance direction across identities', fontsize=9.5)
fig.savefig(f'{OUT}/fig3_battery.png'); plt.close(fig)

# ---------------------------------------------------------------- Fig 4: per-pair + AU group signature
pp = sorted(R['perpair'], key=lambda d: d['acc'])
labels = [d['pair'] for d in pp]; accs = [d['acc'] for d in pp]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 4.2),
                               gridspec_kw={'width_ratios': [2.2, 1]})
cols = [RED if a < 50 else BLUE for a in accs]
ax1.barh(range(len(accs)), accs, color=cols, alpha=0.85)
ax1.axvline(50, ls='--', color=GREY, lw=1)
ax1.set_yticks(range(len(labels))); ax1.set_yticklabels(labels, fontsize=6.8)
ax1.set_xlabel('honest 2-way accuracy (%)'); ax1.set_xlim(40, 62)
ax1.set_title('Per emotion pair (FER-ViT+AU)', fontsize=9)
# AU group signature panel
sig = R['au_signature']
ax2.axis('off')
ax2.set_title('Group-mean AU trace', fontsize=9)
txt = (f"Directional AU shift aligns\nwith the dominant emotion:\n\n"
       f"  cos(shift, pure$_a$-pure$_b$)\n     = {sig['dir_cos_mean']:+.2f} "
       f"({sig['dir_cos_pos']}/{sig['n_pairs']} pairs)\n\n"
       f"Non-negative blend weights:\n"
       f"  dominant  $\\alpha$ = {sig['alpha']:.2f}\n"
       f"  compl.    $\\beta$ = {sig['beta']:.2f}\n"
       f"  ($\\alpha>\\beta$ in {sig['alpha_gt_beta']}/{sig['n_pairs']})\n\n"
       f"Top AUs: {', '.join(sig['top_au'])}\n\n"
       f"A faint, correctly-signed\ngroup trace exists, yet it is\n"
       f"not decodable in unseen\nsubjects (left).")
ax2.text(0.0, 0.98, txt, va='top', ha='left', fontsize=8.0, family='monospace')
fig.savefig(f'{OUT}/fig4_perpair.png'); plt.close(fig)

print('figures written:', [f for f in os.listdir(OUT) if f.endswith('.png')])
