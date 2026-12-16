"""Task 9: multilevel model of the log heating bill, and the model-free region test.

Household i in climate region r (NUTS3; Poland NUTS2), random intercept per region, REML:
    log(bill_ir) = a_country + x_ir' b + g1 log(HDD_r) + g2 CDD_r / 100 + u_r + e_ir,   u_r ~ N(0, s2_u),  e_ir ~ N(0, s2_e)
The 1 x 1 random-effects covariance is s2_u (no random slope: climate has one value per region). ICC = s2_u / (s2_u + s2_e).
Share of regional variance explained by climate = PRV = 1 - s2_u(with climate) / s2_u(without), the proportional reduction of the
region-level variance. Marginal R2 = var(Xb) / (var(Xb) + s2_u + s2_e); conditional R2 adds s2_u to the numerator (Nakagawa and
Schielzeth 2013). Slopes: t tests with Satterthwaite degrees of freedom. Permutation p = (k + 1) / (B + 1)."""
from common import *
from joblib import Parallel, delayed
from scipy.optimize import minimize, minimize_scalar

B = 1999
LADDER = [("A country + climate", []), ("B + household and income", ["log_size", "income_c", "income_missing"]),
          ("C + dwelling", ["log_size", "income_c", "income_missing", "H3f", "H1f", "H2f", "insulation_count"]),
          ("D + heating system group (v12 specification)", ["log_size", "income_c", "income_missing", "H3f", "H1f", "H2f", "insulation_count", "heat_sys"]),
          ("E + detailed fuel, area type", ["log_size", "income_c", "income_missing", "H3f", "H1f", "H2f", "insulation_count", "fuel", "n_heating_sources_f", "area_f"])]


def prep(d, y):
    from lib.identification.multilevel import prepare
    x = prepare(d, y); x["fuel"] = x.primary_heating_fuel.fillna("NA"); x["fuel"] = x.fuel.where(x.groupby("fuel").fuel.transform("size") >= 10, "other")
    x["n_heating_sources_f"] = x.n_heating_sources.fillna(0).clip(upper=3).astype(int).astype(str); x["area_f"] = x.area_type.fillna(0).astype(int).astype(str); return x.reset_index(drop=True)


def X_of(d, terms, climate):
    p = [pd.Series(1.0, d.index, name="const"), pd.get_dummies(d.country, drop_first=True, dtype=float)]
    for t in terms: p.append(pd.get_dummies(d[t], prefix=t, drop_first=True, dtype=float) if d[t].dtype == object else d[t].astype(float))
    if climate: p += [d.log_hdd, d.cdd100]
    X = pd.concat(p, axis=1); X = X.loc[:, (X != 0).any()]; keep = []; Q = np.zeros((len(X), 0))
    front = [c for c in ("const", "log_hdd", "cdd100") if c in X]                      # aliased dummies are dropped, never the climate terms
    for c in front + [c for c in X if c not in front]:
        v = X[c].to_numpy(float); z = v - Q @ (Q.T @ v); z = z - Q @ (Q.T @ z)
        if np.linalg.norm(z) > 1e-7 * np.linalg.norm(v): keep.append(c); Q = np.c_[Q, z / np.linalg.norm(z)]
    return X[keep]


class LMM:
    """Random-intercept model by REML, profiled over s2_u / s2_e; group sums make each evaluation cheap."""
    def __init__(self, X, y, g):
        self.names = list(X.columns); X = X.to_numpy(float); y = np.asarray(y, float); self.X, self.n, self.k = X, *X.shape
        c = pd.factorize(g)[0]; G = c.max() + 1; self.ng = np.bincount(c, minlength=G).astype(float); W = np.c_[X, y]
        self.S = np.zeros((G, W.shape[1])); np.add.at(self.S, c, W); self.A = W.T @ W
        l = minimize_scalar(lambda t: self.dev(np.exp(t)), bounds=(-14, 4), method="bounded", options=dict(xatol=1e-8)).x
        lam = np.exp(l) if self.dev(np.exp(l)) < self.dev(0.0) else 0.0; b, rss, C, _ = self.parts(lam)
        self.s2e = rss / (self.n - self.k); self.s2u = lam * self.s2e; self.b = b; self.V = C * self.s2e; self.reml = -0.5 * self.dev(lam)
    def parts(self, lam):
        w = lam / (1 + self.ng * lam); Q = self.A - (self.S * w[:, None]).T @ self.S; k = self.k; C = np.linalg.inv(Q[:k, :k]); b = C @ Q[:k, k]; return b, Q[k, k] - b @ Q[:k, k], C, np.linalg.slogdet(Q[:k, :k])[1]
    def dev(self, lam):
        _, rss, _, ld = self.parts(lam); v = self.n - self.k; return v * np.log(2 * np.pi * rss / v) + np.log1p(self.ng * lam).sum() + ld + v
    def dev2(self, th):
        u, e = th; _, rss, _, ld = self.parts(u / e); return (self.n - self.k) * np.log(2 * np.pi * e) + np.log1p(self.ng * u / e).sum() + ld + rss / e
    def test(self, name):
        j = self.names.index(name); v = lambda th: self.parts(th[0] / th[1])[2][j, j] * th[1]; th = np.array([max(self.s2u, 1e-8), self.s2e]); h = th * 1e-3; g, H = np.zeros(2), np.zeros((2, 2)); E = np.diag(h)
        for a in range(2):
            g[a] = (v(th + E[a]) - v(th - E[a])) / (2 * h[a])
            for b in range(2): H[a, b] = (self.dev2(th + E[a] + E[b]) - self.dev2(th + E[a] - E[b]) - self.dev2(th - E[a] + E[b]) + self.dev2(th - E[a] - E[b])) / (4 * h[a] * h[b])
        df = 2 * v(th) ** 2 / (g @ (2 * np.linalg.inv(H)) @ g); se = np.sqrt(self.V[j, j]); t = self.b[j] / se; q = stats.t.ppf(.975, df); return dict(coef=self.b[j], se=se, t=t, df=df, p=2 * stats.t.sf(abs(t), df), lo=self.b[j] - q * se, hi=self.b[j] + q * se)
    def r2(self):
        f = np.var(self.X @ self.b); t = f + self.s2u + self.s2e; return f / t, (f + self.s2u) / t


def perm(d, terms, s0, seed):
    from lib.identification.multilevel import REGION_CLIMATE, shuffle_climate
    x = shuffle_climate(d, REGION_CLIMATE, seed); m = LMM(X_of(x, terms, True), x.y, x.climate_region); return 1 - m.s2u / s0, m.b[m.names.index("log_hdd")]


def bills(dev):
    rows, coef = [], []
    for out, nm in (("heating_cost_eur", "heating bill"), ("cost", "total energy bill")):
        d = prep(dev, out)
        for lab, terms in LADDER:
            m0, m1 = LMM(X_of(d, terms, False), d.y, d.climate_region), LMM(X_of(d, terms, True), d.y, d.climate_region); h, c = m1.test("log_hdd"), m1.test("cdd100"); prv = 1 - m1.s2u / m0.s2u
            pm = np.array(Parallel(n_jobs=N_JOBS)(delayed(perm)(d, terms, m0.s2u, SEED + i) for i in range(B))); r = m1.r2(); r0 = m0.r2()
            rows.append({"outcome": nm, "model": lab, "households": len(d), "regions": d.climate_region.nunique(), "countries": d.country.nunique(), "fixed_effects_k": m1.k, "s2_region_without_climate": m0.s2u, "s2_region_with_climate": m1.s2u, "s2_household": m1.s2e,
                         "icc_without_climate": m0.s2u / (m0.s2u + m0.s2e), "icc_with_climate": m1.s2u / (m1.s2u + m1.s2e), "marginal_r2": r[0], "conditional_r2": r[1], "marginal_r2_without_climate": r0[0], "prv_climate": prv, "perm_p_prv": (np.sum(pm[:, 0] >= prv) + 1) / (B + 1),
                         **{f"hdd_{k}": v for k, v in h.items()}, "hdd_pct_per_10pct_colder": 100 * (1.1 ** h["coef"] - 1), "perm_p_hdd": (np.sum(np.abs(pm[:, 1]) >= abs(h["coef"])) + 1) / (B + 1), **{f"cdd_{k}": v for k, v in c.items()}, "permutations_B": B})
            coef += [{"outcome": nm, "model": lab, "term": n, "coef": b, "se": s} for n, b, s in zip(m1.names, m1.b, np.sqrt(np.diag(m1.V)))]
            print(nm, lab, len(d), {k: round(float(v), 4) for k, v in h.items()}, "PRV", round(prv, 3), flush=True)
        import statsmodels.formula.api as smf
        from lib.identification.multilevel import CLIM, HH
        s = smf.mixedlm(f"y ~ {HH} + {CLIM}", d, groups=d.climate_region.astype(str)).fit(reml=True, method=["powell", "lbfgs"]); rows.append({"outcome": nm, "model": "check: statsmodels MixedLM REML, specification D", "households": len(d), "hdd_coef": s.params["log_hdd"], "hdd_se": s.bse["log_hdd"], "s2_region_with_climate": float(s.cov_re.iloc[0, 0]), "s2_household": s.scale})
    T = save(pd.DataFrame(rows), "bill_model.csv"); save(pd.DataFrame(coef), "bill_model_coefficients.csv")
    show(T[["outcome", "model", "hdd_coef", "hdd_se", "hdd_df", "hdd_lo", "hdd_hi", "hdd_p", "perm_p_hdd", "prv_climate", "perm_p_prv", "icc_without_climate", "marginal_r2", "conditional_r2"]], "multilevel bill models")


def region_test(dev):
    rows, rng = [], np.random.default_rng(SEED)
    for r in RSPEC:
        e = label_frame(dev, r)
        for c, g in e.groupby("country"):
            t = pd.crosstab(g.region, g.hc); x, _, df, ex = stats.chi2_contingency(t, correction=False); n = len(g); R = t.shape[0]; v2 = x / n; code = pd.factorize(g.region)[0]; m = np.bincount(code); k = 0; B2 = 4999; pbar = g.hc.mean(); h = g.hc.to_numpy()
            for _ in range(B2):
                o = np.bincount(code, weights=rng.permutation(h), minlength=R); k += ((o - m * pbar) ** 2 / (m * pbar * (1 - pbar))).sum() >= x - 1e-9
            rows.append({"threshold": r, "country": c, "n": n, "regions": R, "chi2": x, "df": df, "p_asymptotic": stats.chi2.sf(x, df), "p_permutation": (k + 1) / (B2 + 1), "cramers_v": np.sqrt(v2), "cramers_v_bias_corrected": np.sqrt(max(0, v2 - (R - 1) / (n - 1)) / min(1, (R - (R - 1) ** 2 / (n - 1)) - 1)), "cells_expected_lt5": int((ex < 5).sum())})
    T = pd.DataFrame(rows); T["p_holm"] = holm(T.p_permutation); show(save(T, "region_test.csv"), "high cost x NUTS2 region")


if __name__ == "__main__":
    dev = load_dev(); region_test(dev); bills(dev)
