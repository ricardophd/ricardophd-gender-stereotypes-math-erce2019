"""Pools the saved fits, writes results_math.json, CSV tables and Figure 4 (country gaps).
Usage: python summarize_math.py <fits folder> <data folder> <output folder>"""
import os, sys, json, glob, pickle
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import post  # pooling helpers (mean sandwich + extra posterior variance)

FITS, DATA, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(OUT, exist_ok=True)
GRADES = ['3', '6']
PVS = range(1, 6)
COUNTRIES = 'ARG BRA COL CRI CUB DOM ECU GTM HND MEX NIC PAN PER PRY SLV URY'.split()
NAMES = dict(ARG='Argentina', BRA='Brazil', COL='Colombia', CRI='Costa Rica', CUB='Cuba', DOM='Dominican Rep.',
             ECU='Ecuador', GTM='Guatemala', HND='Honduras', MEX='Mexico', NIC='Nicaragua', PAN='Panama',
             PER='Peru', PRY='Paraguay', SLV='El Salvador', URY='Uruguay')


def fit(tag):
    p = os.path.join(FITS, tag + '.pkl')
    if not os.path.exists(p):
        return None
    with open(p, 'rb') as h:
        return pickle.load(h)


def fits(tags):
    return [r for r in (fit(t) for t in tags) if r is not None]


def pooled(g, m):
    rs = fits([f'g{g}_{m}_pv{pv}' for pv in PVS])
    return (post.pool(rs), rs) if len(rs) == 5 else (None, rs)


def row(P, c):
    e = post.contrast(P, c)
    return {k: float(v) for k, v in e.items()}


def draws_prob(P, c):
    x = P['draws'] @ np.array([c.get(n, 0.0) for n in P['names']])
    return float((x > 0).mean())


GAPS = post.GAPS
out = {}

# ------------------------------------------------------------------ descriptives from the data
desc = {}
for g in GRADES:
    d = pd.read_csv(os.path.join(DATA, f'analytic_math_g{g}.csv.gz'))
    d = d[d.SEX.notna()].copy()
    d['girl'] = d.SEX.astype(float)
    f = d.FFIT32_01
    d['fam'] = np.select([f.isin([1, 2]), f == 3, f.isin([4, 5])], [0, 1, 2], default=-1)
    e = d.FFIT24_02
    d['ease'] = np.where(e.isin([1, 2, 3, 4, 5]), e, np.nan)
    # country-balanced school weights as in the models: WJ rescaled so each country has equal total
    # country-balanced student weights: school weight WJ rescaled so that every country has the same total (n/16)
    w = d.WJ.astype(float)
    w = w / w.groupby(d.IDCNTRY).transform('sum') * (len(d) / 16)
    d['wt'] = w
    obs = d[d.fam >= 0]
    mt = d.t_girls.isna()
    desc[g] = dict(n=len(d), J=int(d.groupby(['IDCNTRY', 'IDSCHOOL']).ngroups),
                   miss_fam=float((d.fam < 0).mean()),
                   miss_ses=float(d.ISECF.isna().mean()),
                   miss_ease=float(d.ease.isna().mean()),
                   miss_teacher=float(mt.mean()),
                   listwise_M1=float(d.ISECF.isna().mean()),
                   listwise_M2=float(((d.fam < 0) | d.ISECF.isna()).mean()),
                   listwise_M3=float(((d.fam < 0) | d.ISECF.isna() | mt).mean()),
                   listwise_M4=float(((d.fam < 0) | d.ISECF.isna() | d.ease.isna()).mean()),
                   share_boys=float(np.average(obs.fam == 0, weights=obs.wt)),
                   share_none=float(np.average(obs.fam == 1, weights=obs.wt)),
                   share_girls=float(np.average(obs.fam == 2, weights=obs.wt)),
                   girls_parent_girls=float(np.average(obs[obs.girl == 1].fam == 2, weights=obs[obs.girl == 1].wt)),
                   boys_parent_girls=float(np.average(obs[obs.girl == 0].fam == 2, weights=obs[obs.girl == 0].wt)),
                   girls_parent_boys=float(np.average(obs[obs.girl == 1].fam == 0, weights=obs[obs.girl == 1].wt)),
                   boys_parent_boys=float(np.average(obs[obs.girl == 0].fam == 0, weights=obs[obs.girl == 0].wt)),
                   girls_share_students=float(np.average(d.girl, weights=d.wt)))
    cm = d.groupby('IDCNTRY').apply(lambda x: pd.Series({'lw': ((x.fam < 0) | x.ISECF.isna()).mean()}), include_groups=False)
    desc[g]['listwise_M2_range'] = [float(cm.lw.min()), float(cm.lw.max())]
    # mean math score (weighted) by gender and missing family response
    mm = lambda m: float(np.average(d.loc[m, 'MAT_1'], weights=d.loc[m, 'wt']))
    pvs = d[[f'MAT_{k}' for k in range(1, 6)]].values
    wbar = np.average(pvs, axis=0, weights=d.wt)
    desc[g]['math_mean'] = float(wbar.mean())
    desc[g]['math_sd'] = float(np.mean([np.sqrt(np.average((pvs[:, k] - wbar[k]) ** 2, weights=d.wt)) for k in range(5)]))
    desc[g]['math_girls'] = mm(d.girl == 1)
    desc[g]['math_boys'] = mm(d.girl == 0)
    desc[g]['math_missing_fam'] = mm(d.fam < 0)
    desc[g]['math_observed_fam'] = mm(d.fam >= 0)
    # teacher shares: school-level weighted means
    s = d.drop_duplicates(['IDCNTRY', 'IDSCHOOL'])
    sw = s.WJ.astype(float)
    s = s[s.t_girls.notna()]
    sw = s.WJ.astype(float)
    desc[g]['teacher_girls'] = float(np.average(s.t_girls, weights=sw))
    desc[g]['teacher_boys'] = float(np.average(s.t_boys, weights=sw))
    desc[g]['teacher_school_missing'] = float(1 - d.drop_duplicates(['IDCNTRY', 'IDSCHOOL']).t_girls.notna().mean())
    desc[g]['teacher_any_nonzero_girls'] = float((s.t_girls > 0).mean())
    desc[g]['teacher_any_nonzero_boys'] = float((s.t_boys > 0).mean())
out['descriptives'] = desc
if os.environ.get('DESC_ONLY'):
    json.dump(out, open(os.path.join(OUT, 'descriptives_math.json'), 'w'), indent=1)
    print(json.dumps(desc, indent=1))
    sys.exit(0)

# ------------------------------------------------------------------ models
res = {}
for g in GRADES:
    G = {}
    # M0 (ICC) and M1
    for m in ['M0', 'M1']:
        r = fit(f'g{g}_{m}_pv1')
        if r is not None:
            th = r['theta']
            if m == 'M0':
                icc = th[:, 1] ** 2 / (th[:, 1] ** 2 + th[:, 0] ** 2)
                G['icc_M0'] = [float(icc.mean()), float(np.quantile(icc, .025)), float(np.quantile(icc, .975))]
            P = post.pool([r])
            nm = P['names']
            if 'girl' in nm:
                G[f'{m}_gap'] = row(P, {'girl': 1})
    for m in ['M2', 'M3', 'M4']:
        P, rs = pooled(g, m)
        if P is None:
            continue
        se = np.sqrt(np.diag(P['V']))
        keep = [i for i, n in enumerate(P['names']) if 'country' not in n]
        tab = []
        for i in keep:
            n = P['names'][i]
            tab.append(dict(name=n, est=float(P['est'][i]), se=float(se[i]), lo=float(P['est'][i] - 1.96 * se[i]),
                            hi=float(P['est'][i] + 1.96 * se[i])))
        G[m] = dict(coef=tab, n=rs[0]['n'], J=rs[0]['J'], accept=float(np.mean([r['accept'] for r in rs])),
                    var_ratio=float(np.mean([r['var_gw'] / r['var_y'] for r in rs])),
                    tau1=[float(P['theta'][:, 2].mean()), float(np.quantile(P['theta'][:, 2], .025)), float(np.quantile(P['theta'][:, 2], .975))],
                    tau0=[float(P['theta'][:, 1].mean()), float(np.quantile(P['theta'][:, 1], .025)), float(np.quantile(P['theta'][:, 1], .975))],
                    sigma=float(P['theta'][:, 0].mean()), rho=float(P['theta'][:, 3].mean()),
                    missing=rs[0]['missing'])
        vr = G[m]['var_ratio']
        G[m]['tau1_varshare'] = [100 * vr * x ** 2 for x in G[m]['tau1']]
        if m in ('M2', 'M4'):
            G[m]['gaps'] = {k: row(P, c) for k, c in GAPS.items()}
            G[m]['p_gt0'] = {k: draws_prob(P, c) for k, c in {'girl:fam_girls': {'girl:fam_girls': 1}, 'girl:fam_boys': {'girl:fam_boys': 1}}.items()}
            # belief effects for the gender of the child, relative to same-gender schoolmates with 'no difference'
            G[m]['belief_effects'] = {
                'boys_in_girls_families': row(P, {'fam_girls': 1}),
                'boys_in_boys_families': row(P, {'fam_boys': 1}),
                'girls_in_girls_families': row(P, {'fam_girls': 1, 'girl:fam_girls': 1}),
                'girls_in_boys_families': row(P, {'fam_boys': 1, 'girl:fam_boys': 1}),
            }
        if m == 'M3':
            G[m]['teacher'] = {n: row(P, {n: 1}) for n in P['names'] if 'teach' in n}
            G[m]['gap_teacher'] = {n: row(P, {n: 1}) for n in P['names'] if n.startswith('girl:teach')}
        # convergence on the main coefficients
        conv = []
        for r in rs:
            names = [n for n in r['names'] if 'country' not in n]
            ix = [r['names'].index(n) for n in names]
            rh, ess = zip(*[post.split_rhat_ess(r['beta'][:, i]) for i in ix])
            conv.append((max(rh), min(ess)))
        G[m]['rhat_max'] = float(max(c[0] for c in conv))
        G[m]['ess_min'] = float(min(c[1] for c in conv))
        G[m]['ess_pooled_min'] = float(min(post.split_rhat_ess(P['draws'][:, i])[1] for i in keep))
        if m in ('M3', 'M4'):
            r = fit(f'g{g}_{m}_pv1')
            if r is not None and 'vif' in r:
                G[m]['vif_max'] = float(np.max(r['vif'][1]))
        if m == 'M2':
            r = fit(f'g{g}_M2_pv1')
            if r is not None and 'ppc' in r:
                obs, sim = r['ppc']
                lab = ['mean', 'sd', 'gap', 'q10', 'q25', 'q50', 'q75', 'q90']
                G['ppc'] = {k: dict(obs=float(obs[i]), sim=float(sim[:, i].mean()), diff=float(sim[:, i].mean() - obs[i])) for i, k in enumerate(lab)}
                G['famshare_weighted'] = r.get('famshare')
    # second chain
    c2 = fit(f'g{g}_M2chain2_pv1')
    c1 = fit(f'g{g}_M2_pv1')
    if c1 is not None and c2 is not None:
        keep = [i for i, n in enumerate(c1['names']) if 'country' not in n]
        rh = []
        for i in keep:
            x = np.array([c1['beta'][:, i], c2['beta'][:, i]])
            h = x.shape[1]
            W = x.var(1, ddof=1).mean(); B = h * x.mean(1).var(ddof=1)
            rh.append(np.sqrt(((h - 1) / h * W + B / h) / W))
        G['M2_chain2_rhat_max'] = float(max(rh))
    # sensitivity
    sens = {}
    for tag, lab in [('M2cc', 'complete cases'), ('M2unw', 'unweighted'), ('M2diffuse', 'diffuse priors'),
                     ('M2tight', 'tight priors'), ('M4cc', 'M4 complete cases')]:
        r = fit(f'g{g}_{tag}_pv1')
        if r is None:
            continue
        P = post.pool([r])
        sens[tag] = dict(label=lab, n=r['n'], gaps={k: row(P, c) for k, c in GAPS.items()},
                         int_girls=row(P, {'girl:fam_girls': 1}), int_boys=row(P, {'girl:fam_boys': 1}))
    r = fit(f'g{g}_M2_pv1')
    if r is not None:
        P = post.pool([r])
        sens['M2_pv1'] = dict(label='M2, plausible value 1', n=r['n'], gaps={k: row(P, c) for k, c in GAPS.items()},
                              int_girls=row(P, {'girl:fam_girls': 1}), int_boys=row(P, {'girl:fam_boys': 1}))
    G['sensitivity'] = sens
    # countries
    C = {}
    for c in COUNTRIES:
        rs = fits([f'c_{c}_g{g}_pv{pv}' for pv in PVS])
        if len(rs) < 5:
            continue
        P = post.pool(rs)
        C[c] = dict(n=rs[0]['n_full'], gaps={k: row(P, cc) for k, cc in GAPS.items()},
                    int_girls=row(P, {'girl:fam_girls': 1}), int_boys=row(P, {'girl:fam_boys': 1}))
    G['countries'] = C
    res[g] = G
out['models'] = res


def count_dir(G, key, sign, excl):
    c = G['countries']
    k = [v[key] for v in c.values()]
    pos = sum(1 for v in k if v['est'] > 0)
    neg = sum(1 for v in k if v['est'] < 0)
    ex = sum(1 for v in k if (v['lo'] > 0 or v['hi'] < 0))
    return dict(n=len(k), pos=pos, neg=neg, excl_zero=ex)


for g in GRADES:
    G = res[g]
    if G.get('countries'):
        G['country_summary'] = {
            'int_girls': count_dir(G, 'int_girls', 1, 0), 'int_boys': count_dir(G, 'int_boys', 1, 0)}
        gn = {c: v['gaps']['none']['est'] for c, v in G['countries'].items()}
        lo, hi = min(gn, key=gn.get), max(gn, key=gn.get)
        G['country_summary']['gap_none_range'] = {'min': [lo, gn[lo]], 'max': [hi, gn[hi]]}
        gall = {c: [v['gaps'][k]['est'] for k in ('none', 'girls', 'boys')] for c, v in G['countries'].items()}
        G['country_summary']['gap_none_negative_n'] = sum(1 for v in gn.values() if v < 0)

json.dump(out, open(os.path.join(OUT, 'results_math.json'), 'w'), indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))

# ------------------------------------------------------------------ CSV tables
rows = []
for g in GRADES:
    for m in ['M2', 'M3', 'M4']:
        G = res[g].get(m)
        if not G:
            continue
        for t in G['coef']:
            rows.append(dict(grade=g, model=m, **t))
pd.DataFrame(rows).to_csv(os.path.join(OUT, 'coefficients_math.csv'), index=False)
rows = []
for g in GRADES:
    for c, v in res[g].get('countries', {}).items():
        for k in ('none', 'girls', 'boys'):
            rows.append(dict(grade=g, country=NAMES[c], belief=k, **v['gaps'][k]))
pd.DataFrame(rows).to_csv(os.path.join(OUT, 'country_gaps_math.csv'), index=False)

# ------------------------------------------------------------------ Figure 4
if all(res[g].get('countries') for g in GRADES) and all(len(res[g]['countries']) == 16 for g in GRADES):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8.5, 'axes.labelsize': 8.5, 'xtick.labelsize': 7.5,
                         'ytick.labelsize': 8, 'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 400})
    order = sorted(COUNTRIES, key=lambda c: np.mean([res[g]['countries'][c]['gaps']['none']['est'] for g in GRADES]))
    col = {'girls': '#C4501B', 'none': '#333333', 'boys': '#2C6FA8'}
    mk = {'girls': 'o', 'none': 's', 'boys': '^'}
    off = {'girls': 0.22, 'none': 0.0, 'boys': -0.22}
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 6.6), sharey=True, sharex=True)
    for ax, g, lt in zip(axs, GRADES, 'ab'):
        for i, c in enumerate(order):
            if i % 2 == 0:
                ax.axhspan(i - 0.5, i + 0.5, color='#F1F1F1', zorder=0, lw=0)
            for k in ('girls', 'none', 'boys'):
                v = res[g]['countries'][c]['gaps'][k]
                y = i + off[k] * -1
                ax.plot([v['lo'], v['hi']], [y, y], color=col[k], lw=1.0, alpha=0.7, zorder=2)
                ax.plot(v['est'], y, mk[k], color=col[k], ms=4.5, zorder=3, mec='none')
        ax.axvline(0, color='#888888', ls='--', lw=0.9, zorder=1)
        ax.set_yticks(range(16)); ax.set_yticklabels([NAMES[c] for c in order])
        ax.set_ylim(-0.7, 15.7)
        ax.set_xlabel('Girls minus boys (score points)')
        ax.set_title(f'Grade {g}', loc='left', fontsize=8.5)
    for ax, lt in zip(axs, 'ab'):
        ax.text(-0.02 if lt == 'b' else -0.34, 1.035, lt, transform=ax.transAxes, fontsize=9.5, fontweight='bold', va='bottom')
    handles = [Line2D([], [], marker=mk[k], color=col[k], ls='', ms=5, mec='none',
                      label={'girls': 'Girls learn mathematics more easily', 'none': 'No difference',
                             'boys': 'Boys learn mathematics more easily'}[k]) for k in ('girls', 'none', 'boys')]
    fig.legend(handles=handles, loc='upper center', ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(0.55, 1.0),
               title="Family's belief about who learns mathematics more easily", title_fontsize=8.5, handletextpad=0.3, columnspacing=1.6)
    fig.subplots_adjust(top=0.88, left=0.17, right=0.985, wspace=0.05, bottom=0.07)
    # Methods: country-specific M2 fits (five plausible values pooled); points are posterior means of the
    # girls-minus-boys difference within schools for each family belief; bars are design-adjusted 95% intervals.
    fig.savefig(os.path.join(OUT, 'Figure4_country_gaps.png'))
    plt.close(fig)
    print('Figure 4 saved')
print('done')
