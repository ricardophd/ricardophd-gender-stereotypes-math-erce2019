"""Design-weighted Bayesian multilevel model with substantive-model-compatible multiple imputation (ERCE 2019), mathematics.

y_ij = x_within'b_w + x_between'b_b + country effects + u0_j + u1_j * girl_cwc + e_ij
School weights (WJ, rescaled so that every country contributes equally) multiply each school's marginal
log-likelihood (pseudo-likelihood). Within-school weights (WI) are constant inside a school, so the
size-scaled level-1 weight is 1.  Missing covariates are drawn inside the sampler from
p(y | x, current parameters) * p(x | auxiliaries), i.e. compatible with the model being estimated.
"""
import numpy as np, pandas as pd

# Math version: outcome, family belief item and family rating item (ERCE 2019 family questionnaire)
OUTCOME = 'MAT'        # plausible values MAT_1 ... MAT_5
FAM_ITEM = 'FFIT32_01'  # who learns mathematics more easily
EASE_ITEM = 'FFIT24_02' # family rating of the child's ease with mathematics

MODELS = {'M0': dict(), 'M1': dict(girl=1, ses=1),
          'M2': dict(girl=1, ses=1, fam=1),
          'M3': dict(girl=1, ses=1, fam=1, teach=1),
          'M4': dict(girl=1, ses=1, fam=1, ease=1)}


def load(path):
    d = pd.read_csv(path)
    d = d[d.SEX.notna()].sort_values(['IDCNTRY', 'IDSCHOOL', 'IDSTUD']).reset_index(drop=True)
    d['girl'] = d.SEX.astype(float)
    f = d[FAM_ITEM]
    d['fam'] = np.select([f.isin([1, 2]), f == 3, f.isin([4, 5])], [0, 1, 2], default=-1)   # boys, none, girls
    e = d[EASE_ITEM]
    d['ease'] = np.where(e.isin([1, 2, 3, 4, 5]), e.fillna(0) - 1, -1).astype(int)
    return d


def softmax(eta):
    eta = np.column_stack([np.zeros(len(eta)), eta])
    eta -= eta.max(1, keepdims=True)
    p = np.exp(eta)
    return p / p.sum(1, keepdims=True)


class MNL:
    """Multinomial logit with weak ridge prior; one Newton step + Laplace draw per call."""
    def __init__(self, k, p):
        self.k, self.p = k, p
        self.mode = np.zeros((p, k - 1))

    def step(self, X, y, rng, draw=True):
        k, p = self.k, self.p
        P = softmax(X @ self.mode)[:, 1:]
        Y = np.zeros_like(P)
        for c in range(1, k):
            Y[:, c - 1] = (y == c)
        g = (X.T @ (Y - P) - self.mode).T.ravel()
        H = np.zeros((p * (k - 1),) * 2)
        for a in range(k - 1):
            for b in range(a, k - 1):
                w = P[:, a] * ((a == b) - P[:, b])
                blk = (X * w[:, None]).T @ X
                H[a*p:(a+1)*p, b*p:(b+1)*p] = blk
                H[b*p:(b+1)*p, a*p:(a+1)*p] = blk
        H[np.diag_indices_from(H)] += 1.0
        L = np.linalg.cholesky(H)
        d = np.linalg.solve(L.T, np.linalg.solve(L, g))
        self.mode = self.mode + d.reshape(k - 1, p).T
        if not draw:
            return self.mode
        z = np.linalg.solve(L.T, rng.standard_normal(len(g)))
        return self.mode + z.reshape(k - 1, p).T


class Fit:
    def __init__(self, d, model, pv=1, seed=1, weighted=True, complete_case=False,
                 prior_sd=50.0, tau_prior=100.0, country_slopes=True):
        s = MODELS[model]
        self.s, self.model = s, model
        self.rng = np.random.default_rng(seed)
        need = np.ones(len(d), bool)
        if s.get('teach'):
            have = d.groupby('IDCNTRY').t_girls.transform('count') > 0      # Uruguay grade 6 has no item
            need &= have.values
        if complete_case:
            if s.get('ses'):
                need &= d.ISECF.notna().values
            if s.get('fam'):
                need &= (d.fam >= 0).values
            if s.get('ease'):
                need &= (d.ease >= 0).values
            if s.get('teach'):
                need &= d.t_girls.notna().values
        d = d[need].reset_index(drop=True)
        self.d = d
        n = len(d)
        self.n = n
        self.y = d[f'{OUTCOME}_{pv}'].values.astype(float)
        sch = d.groupby(['IDCNTRY', 'IDSCHOOL'], sort=False).ngroup().values
        self.sch = sch
        J = sch.max() + 1
        self.J = J
        self.start = np.r_[0, np.flatnonzero(np.diff(sch)) + 1]
        self.nj = np.diff(np.r_[self.start, n]).astype(float)
        self.countries = list(pd.unique(d.COUNTRY))
        C = len(self.countries)
        self.cidx = pd.Categorical(d.COUNTRY, categories=self.countries).codes.astype(int)
        self.cj = self.cidx[self.start]
        self.strata = pd.factorize(pd.Series(d.COUNTRY.values[self.start]).astype(str) + '_' + pd.Series(d.STRATA.values[self.start]).astype(str))[0]
        # school weights: equal total weighted sample size per country, overall total = n
        wj = d.WJ.values[self.start].astype(float) if weighted else np.ones(J)
        tot = np.bincount(self.cj, weights=wj * self.nj, minlength=C)
        self.wj = wj * (n / C) / tot[self.cj]
        # effect coding of countries
        E = np.zeros((C, C - 1))
        if C > 1:
            E[:C-1] = np.eye(C - 1)
            E[C-1] = -1
        self.E = E
        self.girl = d.girl.values.copy()
        self.gw = self.girl - self.smean(self.girl)
        # covariates with missing values
        self.fam = d.fam.values.copy()
        self.ease = d.ease.values.copy()
        self.mf = self.fam < 0
        self.me = self.ease < 0
        ses = d.ISECF.values.astype(float)
        self.ms = np.isnan(ses)
        cm = pd.Series(ses).groupby(self.cidx).transform('mean').values
        self.ses = np.where(self.ms, cm, ses)
        self.country_slopes = country_slopes and C > 1 and bool(s.get('girl'))
        self.prior_sd, self.tau_prior = prior_sd, tau_prior
        self._aux()
        self._init_missing()
        if s.get('teach'):
            self._init_teacher()
        self.build()
        self.theta = np.array([np.log(80.), np.log(45.), np.log(10.), 0.0])
        self.slope = bool(s.get('girl'))

    # ---------- helpers ----------
    def ssum(self, v):
        return np.add.reduceat(v, self.start, axis=0)

    def smean(self, v):
        return (self.ssum(v) / self.nj)[self.sch]

    def between(self, v):
        """School mean centred at the (unweighted) country mean, per student."""
        m = self.ssum(v) / self.nj
        cm = np.bincount(self.cj, weights=m) / np.bincount(self.cj)
        return (m - cm[self.cj])[self.sch]

    # ---------- covariate (imputation) models ----------
    def _aux(self):
        d, C = self.d, len(self.countries)
        books = d.LIBH.values.astype(float)
        rep = d.REPC.values.astype(float)
        D = np.zeros((self.n, C))
        D[np.arange(self.n), self.cidx] = 1
        cols = [D, D * self.girl[:, None]]
        cols.append(np.column_stack([np.nan_to_num(books) / 3, np.isnan(books), np.nan_to_num(rep), np.isnan(rep)]).astype(float))
        # leave-one-out school shares / means of observed values (school clustering in the covariate models)
        def loo(v, obs):
            s = self.ssum(np.where(obs, v, 0.0))[self.sch] - np.where(obs, v, 0.0)
            c = self.ssum(obs.astype(float))[self.sch] - obs
            tot = np.bincount(self.cidx, weights=np.where(obs, v, 0.0)) / np.bincount(self.cidx, weights=obs.astype(float))
            return (s + 5 * tot[self.cidx]) / (c + 5) - tot[self.cidx]
        obs_f = self.fam >= 0
        cols.append(np.column_stack([loo((self.fam == 0) * 1.0, obs_f), loo((self.fam == 2) * 1.0, obs_f)]))
        self.A = np.column_stack(cols)
        self.loo_ses = loo(self.ses, ~self.ms)
        obs_e = self.ease >= 0
        self.loo_ease = loo(np.where(obs_e, self.ease, 0) * 1.0, obs_e)

    def _famX(self):
        return np.column_stack([self.fam == 0, self.fam == 2, (self.fam == 0) * self.girl, (self.fam == 2) * self.girl]).astype(float)

    def _init_missing(self):
        rng, s = self.rng, self.s
        self.mnl_f = self.mnl_e = None
        if s.get('fam'):
            self.mnl_f = MNL(3, self.A.shape[1])
            obs = ~self.mf
            for _ in range(8):
                self.mnl_f.step(self.A[obs], self.fam[obs], rng, draw=False)
            p = softmax(self.A[self.mf] @ self.mnl_f.mode)
            self.fam[self.mf] = (p.cumsum(1) < rng.random((self.mf.sum(), 1))).sum(1)
        if s.get('ease'):
            X = np.column_stack([self.A, self._famX(), self.loo_ease])
            self.mnl_e = MNL(5, X.shape[1])
            obs = ~self.me
            for _ in range(8):
                self.mnl_e.step(X[obs], self.ease[obs], rng, draw=False)
            p = softmax(X[self.me] @ self.mnl_e.mode)
            self.ease[self.me] = (p.cumsum(1) < rng.random((self.me.sum(), 1))).sum(1)
        # position of each missing value inside its school, for vectorised sequential updates
        def groups(mask):
            idx = np.flatnonzero(mask)
            pos = pd.Series(self.sch[idx]).groupby(self.sch[idx]).cumcount().values
            return [idx[pos == k] for k in range(pos.max() + 1)] if len(idx) else []
        self.gf, self.ge, self.gs = groups(self.mf), groups(self.me), groups(self.ms)

    def _init_teacher(self):
        t = self.d[['t_girls', 't_boys']].values[self.start]
        self.mt = np.isnan(t[:, 0])
        t = t.copy()
        self.tcat = {}
        rng = self.rng
        for c in range(len(self.countries)):
            obs = t[(self.cj == c) & ~self.mt]
            vals, cnt = np.unique(np.round(obs, 2), axis=0, return_counts=True)
            self.tcat[c] = (vals, cnt / cnt.sum())
            miss = np.flatnonzero((self.cj == c) & self.mt)
            if len(miss):
                t[miss] = vals[rng.choice(len(vals), len(miss), p=cnt / cnt.sum())]
        self.t = t

    # ---------- design matrix ----------
    def build(self):
        s, n, C = self.s, self.n, len(self.countries)
        names, cols = ['Intercept'], [np.ones(n)]
        for k in range(C - 1):
            names.append(f'country_{k}')
            cols.append(self.E[self.cidx, k])
        def add(name, v):
            names.append(name)
            cols.append(v)
        if s.get('girl'):
            add('girl', self.gw)
            if self.country_slopes:
                for k in range(C - 1):
                    add(f'girl:country_{k}', self.gw * self.E[self.cidx, k])
        raw = {}
        if s.get('ses'):
            raw['ses'] = self.ses
        if s.get('fam'):
            fg, fb = (self.fam == 2) * 1.0, (self.fam == 0) * 1.0
            raw.update({'fam_girls': fg, 'fam_boys': fb, 'girl:fam_girls': self.girl * fg, 'girl:fam_boys': self.girl * fb})
        if s.get('ease'):
            e = self.ease - 2.0
            raw.update({'ease': e, 'girl:ease': self.girl * e})
        for k, v in raw.items():
            add(k, v - self.smean(v))
        if s.get('girl'):
            add('school_girl', self.between(self.girl))
        for k, v in raw.items():
            if not k.startswith('girl:'):
                add('school_' + k, self.between(v))
        if s.get('teach'):
            tc = np.zeros_like(self.t)
            for j in range(2):
                cm = np.bincount(self.cj, weights=self.t[:, j]) / np.bincount(self.cj)
                tc[:, j] = self.t[:, j] - cm[self.cj]
            for j, nm in enumerate(['teach_girls', 'teach_boys']):
                add(nm, tc[self.sch, j])
                add('girl:' + nm, self.gw * tc[self.sch, j])
        self.names = names
        self.X = np.column_stack(cols)
        self.suff()

    def suff(self):
        X, y = self.X, self.y
        Z = np.column_stack([np.ones(self.n), self.gw])
        self.Z = Z
        Xy = np.column_stack([X, y])
        self.ZtXy = np.stack([self.ssum(Xy), self.ssum(Xy * self.gw[:, None])], axis=1)   # J x 2 x (p+1)
        self.M = np.empty((self.J, 3))
        self.M[:, 0] = self.nj
        self.M[:, 1] = self.ssum(self.gw)
        self.M[:, 2] = self.ssum(self.gw ** 2)
        Xw = Xy * np.sqrt(self.wj[self.sch])[:, None]
        self.G = Xw.T @ Xw
        p = X.shape[1]
        self.p = p
        m0 = np.zeros(p)
        sd = np.full(p, self.prior_sd)
        m0[0], sd[0] = 700, 100
        sd[1:len(self.countries)] = 100
        self.m0, self.prec0 = m0, 1 / sd ** 2

    def Lmat(self, th):
        s, t0, t1, z = np.exp(th[0]), np.exp(th[1]), np.exp(th[2]), th[3]
        rho = np.tanh(z)
        if not self.slope:
            t1, rho = 1e-8, 0.0
        L = np.array([[t0, 0], [t1 * rho, t1 * np.sqrt(1 - rho ** 2)]])
        return s, L, rho

    def Kparts(self, th):
        """Per-school inverse G = (s2 I + L'ML)^-1 and log-determinant."""
        s, L, rho = self.Lmat(th)
        M = self.M
        a, b, c = L[0, 0], L[1, 0], L[1, 1]
        h11 = s*s + a*a*M[:, 0] + 2*a*b*M[:, 1] + b*b*M[:, 2]
        h12 = a*c*M[:, 1] + b*c*M[:, 2]
        h22 = s*s + c*c*M[:, 2]
        det = h11 * h22 - h12 ** 2
        return s, L, rho, h22/det, -h12/det, h11/det, np.log(det) - 4*np.log(s)

    def marginal(self, th):
        s, L, rho, g11, g12, g22, ld = self.Kparts(th)
        B = np.einsum('ab,jbk->jak', L.T, self.ZtXy)
        c11 = np.sqrt(g11)
        c21 = g12 / c11
        c22 = np.sqrt(np.maximum(g22 - c21 ** 2, 0))
        sw = np.sqrt(self.wj)
        F = np.concatenate([(c11*sw)[:, None]*B[:, 0] + (c21*sw)[:, None]*B[:, 1], (c22*sw)[:, None]*B[:, 1]])
        Q = (self.G - F.T @ F) / s**2
        p = self.p
        P = Q[:p, :p] + np.diag(self.prec0)
        b = Q[:p, p] + self.prec0 * self.m0
        R = np.linalg.cholesky(P)
        v = np.linalg.solve(R, b)
        lp = (-0.5 * np.sum(self.wj * (self.nj * 2*np.log(s) + ld)) - 0.5 * Q[p, p]
              - np.log(np.diag(R)).sum() + 0.5 * v @ v)
        # priors: half-Cauchy on SDs (log scale Jacobian), LKJ(2) on the correlation
        lp += th[0] - np.log1p((s/100)**2)
        lp += th[1] - np.log1p((L[0, 0]/self.tau_prior)**2)
        if self.slope:
            t1 = np.exp(th[2])
            lp += th[2] - np.log1p((t1/self.tau_prior)**2) + 2*np.log(1 - rho**2 + 1e-12)
        return lp, R, v

    def draw_beta(self, R, v):
        return np.linalg.solve(R.T, v + self.rng.standard_normal(len(v)))

    # ---------- imputation ----------
    def impute(self, beta, th):
        rng = self.rng
        s, L, rho, g11, g12, g22, _ = self.Kparts(th)
        resid = self.y - self.X @ beta
        Zr = np.column_stack([self.ssum(resid), self.ssum(resid * self.gw)]) @ L   # (L'Z'r)'
        mean_v = np.column_stack([g11*Zr[:, 0] + g12*Zr[:, 1], g12*Zr[:, 0] + g22*Zr[:, 1]])
        c11 = np.sqrt(g11)
        c21 = g12 / c11
        c22 = np.sqrt(np.maximum(g22 - c21**2, 0))
        z = rng.standard_normal((self.J, 2))
        v = mean_v + s * np.column_stack([c11*z[:, 0], c21*z[:, 0] + c22*z[:, 1]])
        u = v @ L.T
        r = resid - u[self.sch, 0] - u[self.sch, 1] * self.gw
        Sr = self.ssum(r)
        b = dict(zip(self.names, beta))
        s2 = s**2
        nj, sch = self.nj, self.sch

        def apply(i, j, da, do):
            r[i] -= do + da
            shift = np.zeros(self.J)
            shift[j] = da
            Sr[j] -= do + da * nj[j]
            r_all = shift[sch]
            r_all[i] = 0
            r[:] -= r_all

        def update_cat(groups, K, current, rawfun, bw, bb, prior):
            """prior: (n_missing_or_all, K) probabilities indexed by student."""
            for i in groups:
                j = sch[i]
                old = rawfun(current[i], i)                       # m x q
                new = np.stack([rawfun(np.full(len(i), k), i) for k in range(K)], axis=1)   # m x K x q
                D = new - old[:, None, :]
                do = D @ bw
                da = (D @ (bb - bw)) / nj[j][:, None]
                n_ = nj[j][:, None]
                sse = -2*da*Sr[j][:, None] + n_*da**2 - 2*do*r[i][:, None] + do**2 + 2*da*do
                lp = np.log(prior[i] + 1e-300) - sse / (2*s2)
                lp -= lp.max(1, keepdims=True)
                P = np.exp(lp)
                P /= P.sum(1, keepdims=True)
                pick = (P.cumsum(1) < rng.random((len(i), 1))).sum(1)
                pick = np.minimum(pick, K - 1)
                rows = np.arange(len(i))
                current[i] = pick
                apply(i, j, da[rows, pick], do[rows, pick])

        if self.s.get('fam'):
            coef = self.mnl_f.step(self.A, self.fam, rng)
            prior = softmax(self.A @ coef)
            bw = np.array([b['fam_girls'], b['fam_boys'], b['girl:fam_girls'], b['girl:fam_boys']])
            bb = np.array([b['school_fam_girls'], b['school_fam_boys'], 0., 0.])
            # SES model given family belief: its density is part of the belief update
            Xs = self._sesX()
            obs = np.ones(self.n, bool)
            gam, sd_s = self._draw_ses_model(Xs)
            lik = np.empty((self.n, 3))
            keep = self.fam.copy()
            for k in range(3):
                self.fam = np.full(self.n, k)
                lik[:, k] = np.exp(-0.5*((self.ses - self._sesX() @ gam)/sd_s)**2)
            self.fam = keep
            prior = prior * (lik + 1e-300)
            if self.s.get('ease'):
                Xe = np.column_stack([self.A, self._famX(), self.loo_ease])
                ce = self.mnl_e.step(Xe, self.ease, rng)
                for k in range(3):
                    self.fam = np.full(self.n, k)
                    pe = softmax(np.column_stack([self.A, self._famX(), self.loo_ease]) @ ce)
                    prior[:, k] *= pe[np.arange(self.n), keep * 0 + self.ease]
                self.fam = keep
            prior /= prior.sum(1, keepdims=True)

            def raw_f(k, i):
                g = self.girl[i]
                fg, fb = (k == 2)*1.0, (k == 0)*1.0
                return np.column_stack([fg, fb, g*fg, g*fb])
            update_cat(self.gf, 3, self.fam, raw_f, bw, bb, prior)
        if self.s.get('ease'):
            Xe = np.column_stack([self.A, self._famX(), self.loo_ease])
            prior = softmax(Xe @ self.mnl_e.step(Xe, self.ease, rng))
            bw = np.array([b['ease'], b['girl:ease']])
            bb = np.array([b['school_ease'], 0.])

            def raw_e(k, i):
                e = k - 2.0
                return np.column_stack([e, self.girl[i]*e])
            update_cat(self.ge, 5, self.ease, raw_e, bw, bb, prior)
        if self.s.get('ses') and self.gs:
            Xs = self._sesX()
            gam, sd_s = self._draw_ses_model(Xs)
            mu = Xs @ gam
            bw, bb = b['ses'], b['school_ses']
            for i in self.gs:
                j = sch[i]
                al = (bb - bw) / nj[j]
                a = nj[j]*al**2 + bw**2 + 2*al*bw
                bb_ = al*Sr[j] + bw*r[i]
                prec = 1/sd_s**2 + a/s2
                mean = (mu[i]/sd_s**2 + (a*self.ses[i] + bb_)/s2) / prec
                new = mean + rng.standard_normal(len(i))/np.sqrt(prec)
                delta = new - self.ses[i]
                self.ses[i] = new
                apply(i, j, al*delta, bw*delta)
        self._dbg = (r.copy(), u)
        if self.s.get('teach') and self.mt.any():
            Srg = self.ssum(r * self.gw)
            for c, (vals, freq) in self.tcat.items():
                js = np.flatnonzero((self.cj == c) & self.mt)
                if not len(js):
                    continue
                D = vals[None, :, :] - self.t[js][:, None, :]         # m x K x 2
                a_ = D @ np.array([b['teach_girls'], b['teach_boys']])
                g_ = D @ np.array([b['girl:teach_girls'], b['girl:teach_boys']])
                sse = (-2*a_*Sr[js][:, None] - 2*g_*Srg[js][:, None] + a_**2*nj[js][:, None]
                       + g_**2*self.M[js, 2][:, None] + 2*a_*g_*self.M[js, 1][:, None])
                lp = np.log(freq)[None, :] - sse/(2*s2)
                lp -= lp.max(1, keepdims=True)
                P = np.exp(lp)
                P /= P.sum(1, keepdims=True)
                pick = np.minimum((P.cumsum(1) < rng.random((len(js), 1))).sum(1), len(freq)-1)
                self.t[js] = vals[pick]
        self.build()

    def _sesX(self):
        cols = [self.A, self.loo_ses[:, None]]
        if self.s.get('fam'):
            cols.append(self._famX())
        return np.column_stack(cols)

    def _draw_ses_model(self, Xs):
        rng = self.rng
        obs = ~self.ms
        X, y = Xs[obs], self.ses[obs]
        P = X.T @ X + 0.01*np.eye(X.shape[1])
        m = np.linalg.solve(P, X.T @ y)
        rss = np.sum((y - X @ m)**2)
        sd = np.sqrt(rss / rng.chisquare(len(y) - X.shape[1]))
        R = np.linalg.cholesky(P)
        return m + sd*np.linalg.solve(R.T, rng.standard_normal(len(m))), sd

    # ---------- design-based (sandwich) covariance of the fixed effects ----------
    def sandwich(self, beta, th):
        s, L, rho, g11, g12, g22, _ = self.Kparts(th)
        p = self.p
        B = np.einsum('ab,jbk->jak', L.T, self.ZtXy)                     # J x 2 x (p+1)
        Bx = B[:, :, :p]
        Br = B[:, :, p] - Bx @ beta                                      # J x 2
        GBr = np.column_stack([g11*Br[:, 0] + g12*Br[:, 1], g12*Br[:, 0] + g22*Br[:, 1]])
        Xr = self.ssum(self.X * (self.y - self.X @ beta)[:, None])
        scores = self.wj[:, None] * (Xr - np.einsum('ja,jak->jk', GBr, Bx)) / s**2
        meat = np.zeros((p, p))
        for h in np.unique(self.strata):
            S = scores[self.strata == h]
            if len(S) > 1:
                S = S - S.mean(0)
                meat += len(S)/(len(S)-1) * S.T @ S
        _, R, _ = self.marginal(th)
        Ai = np.linalg.inv(R @ R.T)
        return Ai @ meat @ Ai, Ai

    # ---------- sampler ----------
    def run(self, burn=400, keep=800, thin=2, imp_every=5, n_sand=8):
        rng = self.rng
        miss = (self.mf.any() and self.s.get('fam')) or (self.ms.any() and self.s.get('ses')) or \
               (self.me.any() and self.s.get('ease')) or (self.s.get('teach') and self.mt.any())
        free = [0, 1] + ([2, 3] if self.slope else [])
        th = self.theta.copy()
        cur, R, v = self.marginal(th)
        cov = np.diag([0.01, 0.03, 0.1, 0.15])[np.ix_(free, free)]**2
        scale = 1.0
        hist, acc = [], []
        beta = self.draw_beta(R, v)
        draws = {'beta': [], 'theta': [], 'tvar': []}
        sands, Ais = [], []
        sand_at = set(np.linspace(burn, burn + keep - 1, n_sand).astype(int))
        for it in range(burn + keep):
            for _ in range(2):
                prop = th.copy()
                prop[free] += rng.multivariate_normal(np.zeros(len(free)), cov * scale)
                new = self.marginal(prop)
                a = np.log(rng.random()) < new[0] - cur
                if a:
                    th, (cur, R, v) = prop, new
                acc.append(a)
            hist.append(th[free].copy())
            if it < burn and it and it % 50 == 0:
                rate = np.mean(acc[-100:])
                scale *= np.exp((rate - 0.3) * 1.5)
                if it >= 150:
                    H = np.array(hist[it//2:])
                    cov = np.cov(H.T) + np.eye(len(free))*1e-6
                    if it == 150:
                        scale = 2.8**2/len(free)
            beta = self.draw_beta(R, v)
            if miss and it % imp_every == 0:
                self.impute(beta, th)
                cur, R, v = self.marginal(th)
                beta = self.draw_beta(R, v)
            if it >= burn and (it - burn) % thin == 0:
                draws['beta'].append(beta)
                s, L, rho = self.Lmat(th)
                draws['theta'].append([s, L[0, 0], np.exp(th[2]) if self.slope else 0.0, rho])
            if it in sand_at:
                V, Ai = self.sandwich(beta, th)
                sands.append(V)
                Ais.append(Ai)
        self.last = (beta, th)
        return dict(beta=np.array(draws['beta']), theta=np.array(draws['theta']), names=self.names,
                    sand=np.mean(sands, 0), Ainv=np.mean(Ais, 0), accept=float(np.mean(acc[2*burn:])),
                    n=self.n, J=self.J, var_gw=float(np.average(self.gw**2, weights=self.wj[self.sch])),
                    var_y=float(np.cov(self.y, aweights=self.wj[self.sch])),
                    countries=self.countries)
