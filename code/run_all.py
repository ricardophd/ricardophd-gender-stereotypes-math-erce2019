"""Runs every model of the revision. Usage: python run_all.py <data folder> <output folder>
Each fit is saved on its own, so an interrupted run resumes where it stopped."""
import os, sys, time, pickle
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import numpy as np
import multiprocessing as mp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mlm

DATA, OUT = sys.argv[1], sys.argv[2]
LONG = dict(burn=500, keep=1600, thin=4, imp_every=5, n_sand=8)


def vif_table(f):
    keep = [i for i, n in enumerate(f.names) if 'country' not in n and n != 'Intercept']
    X = f.X[:, keep]
    w = f.wj[f.sch]
    # country fixed effects partialled out
    X = X - np.array([np.average(X[f.cidx == c], axis=0, weights=w[f.cidx == c]) for c in range(len(f.countries))])[f.cidx]
    S = np.cov(X.T, aweights=w)
    R = S / np.sqrt(np.outer(np.diag(S), np.diag(S)))
    names = [f.names[i] for i in keep]
    return names, np.diag(np.linalg.inv(R)), R


def ppc(f, res, reps=200):
    rng = np.random.default_rng(5)
    w = f.wj[f.sch]
    def stats(y):
        o = np.argsort(y)
        cw = np.cumsum(w[o]) / w.sum()
        q = np.interp([.1, .25, .5, .75, .9], cw, y[o])
        mean = np.average(y, weights=w)
        sd = np.sqrt(np.average((y - mean) ** 2, weights=w))
        gap = np.average(y[f.girl == 1], weights=w[f.girl == 1]) - np.average(y[f.girl == 0], weights=w[f.girl == 0])
        return np.r_[mean, sd, gap, q]
    idx = rng.choice(len(res['beta']), reps)
    out = []
    for k in idx:
        s, t0, t1, rho = res['theta'][k]
        L = np.array([[t0, 0], [t1 * rho, t1 * np.sqrt(1 - rho ** 2)]])
        u = rng.standard_normal((f.J, 2)) @ L.T
        y = f.X @ res['beta'][k] + u[f.sch, 0] + u[f.sch, 1] * f.gw + s * rng.standard_normal(f.n)
        out.append(stats(y))
    return stats(f.y), np.array(out)


def job(spec):
    tag, grade, model, pv, kw, run_kw, country = spec
    path = os.path.join(OUT, tag + '.pkl')
    if os.path.exists(path):
        return tag, 0
    t = time.time()
    d = mlm.load(os.path.join(DATA, f'analytic_math_g{grade}.csv.gz'))
    if country:
        d = d[d.COUNTRY == country].reset_index(drop=True)
    f = mlm.Fit(d, model, pv=pv, seed=int(grade) * 10000 + pv * 100 + len(tag), **kw)
    res = f.run(**run_kw)
    res['n_full'] = len(d)
    res['missing'] = dict(fam=float(f.mf.mean()), ses=float(f.ms.mean()), ease=float(f.me.mean()),
                          teach=float(f.mt[f.sch].mean()) if hasattr(f, 'mt') else None)
    if tag.endswith('_M3_pv1') or tag.endswith('_M4_pv1'):
        res['vif'] = vif_table(f)
    if tag.endswith('_M2_pv1') and not country:
        res['ppc'] = ppc(f, res)
        res['famshare'] = [float(np.average(f.fam == k, weights=f.wj[f.sch])) for k in range(3)]
    res['seconds'] = time.time() - t
    with open(path + '.tmp', 'wb') as h:
        pickle.dump(res, h)
    os.replace(path + '.tmp', path)
    return tag, res['seconds']


def specs():
    out = []
    for pv in range(1, 6):
        for g in '36':
            for m in ['M2', 'M4', 'M3']:
                out.append((f'g{g}_{m}_pv{pv}', g, m, pv, {}, LONG, None))
    for g in '36':
        out.append((f'g{g}_M0_pv1', g, 'M0', 1, {}, LONG, None))
        out.append((f'g{g}_M1_pv1', g, 'M1', 1, {}, LONG, None))
        out.append((f'g{g}_M2chain2_pv1', g, 'M2', 1, {}, dict(LONG), None))
        out.append((f'g{g}_M2cc_pv1', g, 'M2', 1, dict(complete_case=True), LONG, None))
        out.append((f'g{g}_M4cc_pv1', g, 'M4', 1, dict(complete_case=True), LONG, None))
        out.append((f'g{g}_M2unw_pv1', g, 'M2', 1, dict(weighted=False), LONG, None))
        out.append((f'g{g}_M2diffuse_pv1', g, 'M2', 1, dict(prior_sd=1000.0), LONG, None))
        out.append((f'g{g}_M2tight_pv1', g, 'M2', 1, dict(prior_sd=10.0, tau_prior=10.0), LONG, None))
    countries = 'ARG BRA COL CRI CUB DOM ECU GTM HND MEX NIC PAN PER PRY SLV URY'.split()
    short = dict(burn=400, keep=800, thin=2, imp_every=5, n_sand=6)
    for pv in range(1, 6):
        for g in '36':
            for c in countries:
                out.append((f'c_{c}_g{g}_pv{pv}', g, 'M2', pv, {}, short, c))
    return out


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    todo = specs()
    # 'spawn' and long-lived workers: forking replacement workers after every fit could deadlock
    with mp.get_context('spawn').Pool(2) as pool:
        for i, (tag, sec) in enumerate(pool.imap_unordered(job, todo, chunksize=1)):
            print(f'{i + 1}/{len(todo)} {tag} {sec:.0f}s', flush=True)
