"""Figures 2 and 3: model diagram and imputation diagram (math version).
Usage: python make_diagrams.py <output folder>
Drawn in the style of Kruschke (2015): distribution glyphs, arrows from priors to parameters to likelihood."""
import sys, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = sys.argv[1] if len(sys.argv) > 1 else '.'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'mathtext.fontset': 'dejavusans', 'savefig.dpi': 400,
                     'pdf.fonttype': 42})
FS, FS_S = 8.5, 7.5  # two sizes only: labels and annotations


def canvas(w, h, xmax, ymax):
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, xmax); ax.set_ylim(0, ymax); ax.axis('off')
    return fig, ax


def normal(ax, cx, cy, w, h, top, inner, ifs=FS_S):
    x = np.linspace(-2.6, 2.6, 80)
    y = np.exp(-x ** 2 / 2)
    ax.plot(cx + x / 2.6 * w / 2, cy + y * h, 'k', lw=1.4, solid_capstyle='round')
    ax.plot([cx - w / 2, cx + w / 2], [cy, cy], 'k', lw=1.4)
    ax.text(cx, cy + h + 2.2, top, ha='center', va='bottom', fontsize=FS)
    ax.text(cx, cy + 0.9, inner, ha='center', va='bottom', fontsize=ifs)


def halfcauchy(ax, cx, cy, w, h, top, inner):
    x = np.linspace(0, 3.6, 80)
    y = 1 / (1 + x ** 2)
    xs = cx - w / 2 + x / 3.6 * w
    ax.plot(xs, cy + y * h, 'k', lw=1.4)
    ax.plot([cx - w / 2, cx - w / 2], [cy, cy + h], 'k', lw=1.4)
    ax.plot([cx - w / 2, cx + w / 2], [cy, cy], 'k', lw=1.4)
    ax.text(cx, cy + h + 2.2, top, ha='center', va='bottom', fontsize=FS)
    ax.text(cx + w * 0.12, cy + h * 0.45, inner, ha='left', va='bottom', fontsize=FS_S)


def parab(ax, cx, cy, w, h, top, inner):
    x = np.linspace(-1, 1, 60)
    ax.plot(cx + x * w / 2, cy + (1 - x ** 2) * h, 'k', lw=1.4)
    ax.plot([cx - w / 2, cx + w / 2], [cy, cy], 'k', lw=1.4)
    ax.text(cx, cy + h + 2.2, top, ha='center', va='bottom', fontsize=FS)
    ax.text(cx, cy + 0.9, inner, ha='center', va='bottom', fontsize=FS_S)


def bars(ax, cx, cy, heights, bw, gap, scale):
    n = len(heights)
    total = n * bw + (n - 1) * gap
    x0 = cx - total / 2
    for i, hh in enumerate(heights):
        ax.add_patch(plt.Rectangle((x0 + i * (bw + gap), cy), bw, hh * scale, fill=False, lw=1.4, ec='k'))
    ax.plot([x0 - 2, x0 + total + 2], [cy, cy], 'k', lw=1.4)


def arrow(ax, x0, y0, x1, y1, lab=None, side=2.5):
    ax.annotate('', xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle='-|>', lw=1.2, color='k', shrinkA=0, shrinkB=0, mutation_scale=9))
    if lab:
        ax.text((x0 + x1) / 2 + side, (y0 + y1) / 2, lab, ha='left', va='center', fontsize=FS)


# ---------------------------------------------------------------- Figure 2
fig, ax = canvas(7.2, 7.5, 100, 104)
ax.set_ylim(-3, 104)
normal(ax, 11.5, 90, 15, 7, 'normal', '700, 100')
normal(ax, 30, 90, 15, 7, 'normal', '0, 100')
normal(ax, 49.5, 90, 15, 7, 'normal', '0, 50')
halfcauchy(ax, 69.5, 90, 15, 7, 'half-Cauchy', '0, 100')
parab(ax, 89, 90, 15, 7, 'LKJ', '2')
for x, tex in [(11.5, r'$\beta_0$'), (30, r'$\alpha_c$'), (49.5, r'$\beta_1,\ \delta_c,\ \beta_W,$' + '\n' + r'$\beta_B,\ \beta_{CL}$'),
               (69.5, r'$\tau_0,\ \tau_1$'), (89, r'$\rho$')]:
    arrow(ax, x, 89, x, 82, '~')
    ax.text(x, 77.5, tex, ha='center', va='center', fontsize=FS + 1)
for x in (11.5, 30, 49.5):
    arrow(ax, x, 73, x, 54)
arrow(ax, 69.5, 75, 76, 69.5)
arrow(ax, 89, 75, 83, 69.5)
normal(ax, 79.5, 56, 22, 7, 'bivariate normal', r'$\mathbf{0},\ \mathbf{T}(\tau_0,\tau_1,\rho)$', ifs=FS_S)
arrow(ax, 79.5, 55.5, 79.5, 52, None)
ax.text(81, 53.8, r'$\sim\ j$', fontsize=FS, va='center')
ax.add_patch(plt.Rectangle((1, 43), 98, 8.5, fill=False, lw=1.4, ec='k'))
ax.text(3, 47.2, r'$\mu_{ij}\ =\ \beta_0\ +\ \alpha_c\ +\ (\beta_1+\delta_c)\,\tilde g\ +\ \tilde{\mathbf{x}}^\prime\beta_W\ +\ \bar{\mathbf{z}}^\prime\beta_B\ +\ \beta_{CL}\,\tilde g\,w\ +\ u_{0j}+u_{1j}\tilde g$',
        fontsize=FS, va='center')
arrow(ax, 38, 43, 38, 31, '=', side=-3)
halfcauchy(ax, 72, 28, 15, 6.5, 'half-Cauchy', '0, 100')
ax.text(60, 33, r'$\sigma\ \sim$', fontsize=FS, ha='right', va='center')
arrow(ax, 63.5, 31, 54, 27.5)
normal(ax, 40, 14, 26, 11, 'normal', r'$\mu_{ij},\ \sigma$')
arrow(ax, 40, 13, 40, 6, r'$\sim\ i\,|\,j$')
ax.text(40, 3.2, r'$y_{ij}$  (one plausible value of mathematics)', ha='center', va='center', fontsize=FS + 1)
ax.text(50, -1.6, r"Pseudo-likelihood: the school weight $w_j$ multiplies school $j$'s log marginal likelihood",
        ha='center', va='center', fontsize=FS_S)
fig.savefig(os.path.join(OUT, 'Figure2_outcome_model_diagram.png'))
plt.close(fig)

# ---------------------------------------------------------------- Figure 3
fig, ax = canvas(7.2, 6.2, 100, 86)
BOXTXT = 'Missing value drawn  $\\propto$  covariate model $\\times$ mathematics likelihood (Figure 2)'
for x, t in [(18, 'Family belief, child rating'), (52, 'Family SES (ISECF)'), (86, 'Teacher shares')]:
    ax.text(x, 84, t, ha='center', va='center', fontsize=FS, fontweight='bold')
for x in (35.5, 70.5):
    ax.plot([x, x], [2, 80], 'k', lw=0.9, ls=(0, (3, 3)))
# left column
normal(ax, 18, 62, 16, 8, 'normal', '0, 1')
arrow(ax, 18, 61, 18, 55, '~')
ax.text(18, 52.2, r'$\boldsymbol{\gamma}_k$', ha='center', va='center', fontsize=FS + 2)
arrow(ax, 18, 49.5, 18, 44)
ax.text(18, 41, r'$\pi_{ik}=\mathrm{softmax}_k(\mathbf{a}_i^\prime\boldsymbol{\gamma})$', ha='center', va='center', fontsize=FS)
arrow(ax, 18, 38.5, 18, 33, '=')
ax.text(18, 31.2, 'categorical', ha='center', fontsize=FS)
bars(ax, 18, 22, [0.35, 1.0, 0.6], 4.2, 1.6, 7)
arrow(ax, 18, 21, 18, 14, '~')
ax.text(18, 11, r'$x_i$ (3 or 5 categories)', ha='center', va='center', fontsize=FS)
# middle column
normal(ax, 44, 62, 16, 8, 'normal', r'0, 10$\,\sigma_s$')
halfcauchy(ax, 63, 62, 14, 8, 'improper', r'$\propto 1/\sigma_s$')
arrow(ax, 44, 61, 44, 55, '~'); arrow(ax, 63, 61, 63, 55, '~')
ax.text(44, 52.2, r'$\boldsymbol{\eta}$', ha='center', va='center', fontsize=FS + 2)
ax.text(63, 52.2, r'$\sigma_s$', ha='center', va='center', fontsize=FS + 2)
arrow(ax, 44, 49.5, 49, 43)
ax.text(52, 41, r'$m_i=\mathbf{b}_i^\prime\boldsymbol{\eta}$', ha='center', va='center', fontsize=FS)
arrow(ax, 52, 38.5, 52, 33, '=')
arrow(ax, 63, 49.5, 58.5, 33)
normal(ax, 52, 19, 22, 9, 'normal', r'$m_i,\ \sigma_s$')
arrow(ax, 52, 18, 52, 13, '~')
ax.text(52, 10, r'$\mathrm{SES}_i$', ha='center', va='center', fontsize=FS + 1)
# right column
ax.text(86, 51, 'observed share pairs\nin other schools of\ncountry $c$, with their\nrelative frequencies', ha='center', va='center', fontsize=FS)
arrow(ax, 86, 43, 86, 33, '=')
ax.text(86, 31.2, 'categorical', ha='center', fontsize=FS)
bars(ax, 86, 22, [0.75, 0.4, 1.0, 0.3, 0.6], 3.2, 1.0, 7)
arrow(ax, 86, 21, 86, 14, '~')
ax.text(86, 11, r'$\mathbf{w}_{jc}$ (girls, boys)', ha='center', va='center', fontsize=FS)
ax.add_patch(plt.Rectangle((1, 0.5), 98, 5.5, fill=False, lw=1.4, ec='k', clip_on=False))
ax.text(50, 3.25, BOXTXT, ha='center', va='center', fontsize=FS)
fig.savefig(os.path.join(OUT, 'Figure3_imputation_diagram.png'))
plt.close(fig)
print('saved Figures 2 and 3')
