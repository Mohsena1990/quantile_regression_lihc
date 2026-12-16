"""Task 4: do low-income households above a threshold report more hardship? Validity regressions, paired threshold differences,
effect sizes, equivalence, power and hidden energy poverty.
Criteria: hardship (S8 >= 3, general income stress, 5 countries); cold home (C1A: winter temperature 19 C or below) and bill problem
(C5B: "paying the bill is not a problem for me" answered "not at all / not really") -- energy-specific, asked in HUNGARY AND SPAIN ONLY;
aid (S7: public aid for energy bills, a policy outcome, reported separately)."""
from common import *
import statsmodels.api as sm
import statsmodels.formula.api as smf
from joblib import Parallel, delayed
from sklearn.model_selection import KFold
from statsmodels.stats.power import NormalIndPower
from lib.identification.lines import NEED_CLIM, NEED_NOCLIM, quantile_line

CRIT = {"hardship": "income hardship (S8 >= 3)", "cold_home": "cold home (C1A <= 19 C)", "bill_problem": "bill is a problem (C5B)",
        "cold_or_bill": "cold home or bill problem", "aid": "received energy-bill aid (S7)"}
LINES = ["R0", "R1", "R2", "R3", "R2_50", "R3_50"]
MARGIN = 0.05


def add(d):
    d = d.copy(); d["cold_or_bill"] = d[["cold_home", "bill_problem"]].max(axis=1).where(d[["cold_home", "bill_problem"]].notna().all(axis=1))
    return d


def coverage(dev):
    lab = add(eligible(dev, "burden")); lo = lab[lab.income_bracket <= 3]
    rows = [{"criterion": k, "label": v, "country": c, "n_low_income": int((lo.country == c).sum()), "n_valid": int(lo.loc[lo.country == c, k].notna().sum()),
             "events": int(lo.loc[lo.country == c, k].sum()), "share": lo.loc[lo.country == c, k].mean(), "share_not_low_income": lab.loc[(lab.country == c) & (lab.income_bracket > 3), k].mean()}
            for k, v in {**CRIT, "partial_heating": "heats only rooms in use (C3), context only"}.items() for c in COUNTRIES]
    show(save(pd.DataFrame(rows), "validity_coverage.csv"), "criteria among low-income households")


def regress(L):
    rows = []
    for r in LINES:
        e = add(L[r]); lo = e[e.li == 1]
        for k in CRIT:
            for c in [ALL] + COUNTRIES:
                g = (lo if c == ALL else lo[lo.country == c]).dropna(subset=[k]); g = g[g.groupby("country")[k].transform("size") > 0]
                if len(g) < 30 or g.hc.sum() < 5 or g[k].sum() < 5 or (1 - g[k]).sum() < 5:
                    if len(g): rows.append({"threshold": r, "criterion": k, "country": c, "weighted": False, "n": len(g), "events": int(g[k].sum()), "note": "too few events"})
                    continue
                for w in (False, True):
                    g2 = g.assign(inc=g.income_bracket.astype(int).astype(str))
                    f = f"{k} ~ hc + C(inc)" + (" + C(country)" if g.country.nunique() > 1 else "")
                    try:
                        m = smf.glm(f, g2, family=sm.families.Binomial(), freq_weights=g2.w if w else None).fit(cov_type="HC1")
                    except Exception as ex:
                        rows.append({"threshold": r, "criterion": k, "country": c, "weighted": w, "n": len(g), "note": type(ex).__name__}); continue
                    b, s = m.params["hc"], m.bse["hc"]; p1, p0 = g.loc[g.hc == 1, k].mean(), g.loc[g.hc == 0, k].mean(); n1, n0 = int(g.hc.sum()), int((1 - g.hc).sum())
                    se = np.sqrt(p1 * (1 - p1) / n1 + p0 * (1 - p0) / n0)
                    sep = abs(b) > 10 or s > 10
                    rows.append({"threshold": r, "criterion": k, "country": c, "weighted": w, "n": len(g), "n_high_cost": n1, "events": int(g[k].sum()),
                                 "or": np.nan if sep else np.exp(b), "or_lo": np.nan if sep else np.exp(b - 1.96 * s), "or_hi": np.nan if sep else np.exp(b + 1.96 * s), "wald_chi2": np.nan if sep else (b / s) ** 2, "df": 1,
                                 "p": np.nan if sep else m.pvalues["hc"], "share_hc": p1, "share_not_hc": p0, "gap": p1 - p0, "gap_lo": p1 - p0 - 1.96 * se, "gap_hi": p1 - p0 + 1.96 * se,
                                 "cohen_h": cohen_h(p1, p0), "p_tost_5pp": max(stats.norm.sf((p1 - p0 + MARGIN) / se), stats.norm.cdf((p1 - p0 - MARGIN) / se)) if se > 0 else np.nan,
                                 "note": "separation" if sep else ""})
    T = pd.DataFrame(rows); T["p_holm"] = np.nan
    for _, i in T[T.p.notna()].groupby(["criterion", "country", "weighted"]).groups.items():
        T.loc[i, "p_holm"] = holm(T.loc[i, "p"])                   # family = the six thresholds for one criterion and scope
    T["equivalent_within_5pp"] = T.p_tost_5pp < 0.05
    save(T, "validity.csv")
    show(T[(T.country == ALL) & ~T.weighted][["criterion", "threshold", "n", "n_high_cost", "events", "or", "or_lo", "or_hi", "wald_chi2", "p", "p_holm", "gap", "cohen_h", "p_tost_5pp"]], "validity, all countries with the item")
    show(T[(T.country != ALL) & ~T.weighted & (T.criterion == "hardship")][["country", "threshold", "n", "n_high_cost", "or", "or_lo", "or_hi", "p", "gap", "gap_lo", "gap_hi"]], "hardship by country")


def fast_threshold(g, rule, tau, fold, match):
    """The threshold of 03 on a bootstrap sample; copies of one household stay in the same fold."""
    if rule == "R0":
        t = np.full(len(g), g.cost.quantile(tau))
    elif rule == "R1":
        t = (g.cost / g.income_eur_total).quantile(tau) * g.income_eur_total.to_numpy()
    else:
        t = np.zeros(len(g))
        for f in range(5):
            t[fold == f] = quantile_line(g[fold != f], g[fold == f], NEED_CLIM if rule == "R3" else NEED_NOCLIM, tau)
    t = pd.Series(np.maximum(t, 1.0), index=g.index)
    return t * calibration_factor(g.cost, t, TARGET_SHARE) if match else t


def _boot(e, folds, seed):
    rng, hc = np.random.default_rng(seed), {r: [] for r in LINES}; parts = []
    for c, g in e.groupby("country"):
        i = rng.integers(0, len(g), len(g))
        b, f = g.iloc[i].reset_index(drop=True), folds[c][i]; parts.append(b)
        for r in LINES:
            base = r[:2]; hc[r].append((b.cost > fast_threshold(b, base, TAU_HILLS if "_" in r else TAU_MATCH, f, "_" not in r)).astype(int).to_numpy())
    b = pd.concat(parts, ignore_index=True); lo = (b.income_bracket <= 3).to_numpy(); out = {}
    for k in CRIT:
        for c in [ALL] + COUNTRIES:
            ok = lo & b[k].notna().to_numpy() & (True if c == ALL else (b.country == c).to_numpy())
            for r in LINES:
                h, y = np.concatenate(hc[r])[ok], b[k].to_numpy()[ok]
                out[(k, c, r)] = y[h == 1].mean() - y[h == 0].mean() if 0 < h.sum() < len(h) else np.nan
    return out


def paired(dev, B=1000):
    e = add(eligible(dev, "burden"))[["country", "cost", "income_bracket", "income_eur_total", *dict.fromkeys(NEED_CLIM), *CRIT]]
    folds = {}
    for c, g in e.groupby("country"):
        f = np.zeros(len(g), int)
        for j, (_, te) in enumerate(KFold(5, shuffle=True, random_state=7).split(g)):
            f[te] = j
        folds[c] = f
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        point = _boot_point(e, folds)
        bs = pd.DataFrame(Parallel(n_jobs=N_JOBS)(delayed(_boot)(e, folds, SEED + i) for i in range(B)))
    rows = []
    for k in CRIT:
        for c in [ALL] + COUNTRIES:
            for a, b in (("R1", "R0"), ("R2", "R0"), ("R3", "R0"), ("R2", "R1"), ("R3", "R1"), ("R3", "R2"), ("R2_50", "R0"), ("R3_50", "R0")):
                d = (bs[(k, c, a)] - bs[(k, c, b)]).dropna()
                if len(d) < 0.9 * B:
                    continue
                est, se = point[(k, c, a)] - point[(k, c, b)], d.std(ddof=1)
                rows.append({"criterion": k, "country": c, "comparison": f"{a} - {b}", "gap_a": point[(k, c, a)], "gap_b": point[(k, c, b)], "difference": est, "se": se,
                             "lo": d.quantile(.025), "hi": d.quantile(.975), "p": 2 * stats.norm.sf(abs(est / se)), "p_tost_5pp": max(stats.norm.sf((est + MARGIN) / se), stats.norm.cdf((est - MARGIN) / se)), "B": len(d)})
    T = pd.DataFrame(rows); T["p_holm"] = np.nan
    for _, i in T.groupby(["criterion", "country"]).groups.items():
        T.loc[i, "p_holm"] = holm(T.loc[i, "p"])
    T["equivalent_within_5pp"] = T.p_tost_5pp < 0.05
    save(T, "validity_paired.csv"); show(T[(T.country == ALL)].drop(columns=["country", "B", "se"]), "paired differences between thresholds")


def _boot_point(e, folds):
    class _R:                                                     # identity "resample"
        def integers(self, a, n, size): return np.arange(size)
    orig = np.random.default_rng
    try:
        np.random.default_rng = lambda *_: _R()
        return _boot(e, folds, 0)
    finally:
        np.random.default_rng = orig


def power(L):
    rows, P = [], NormalIndPower()
    for r in LINES:
        e = add(L[r])
        for k in ("hardship", "cold_home", "bill_problem", "aid"):
            for c in [ALL] + COUNTRIES:
                g = e[(e.li == 1) & e[k].notna() & (True if c == ALL else e.country == c)]
                n1, n0 = int(g.hc.sum()), int((1 - g.hc).sum())
                if n1 < 2 or n0 < 2: continue
                p0 = g.loc[g.hc == 0, k].mean(); f = lambda d: P.power(abs(cohen_h(min(p0 + d, .999), p0)), n1, 0.05, ratio=n0 / n1)
                grid = np.arange(0.005, 0.999 - p0, 0.005); ok = [d for d in grid if f(d) >= 0.8]
                rows.append({"threshold": r, "criterion": k, "country": c, "n_high_cost": n1, "n_not_high_cost": n0, "base_rate": p0, "power_gap_5pp": f(.05), "power_gap_10pp": f(.10), "power_gap_15pp": f(.15),
                             "detectable_gap_80pct_power": ok[0] if ok else np.nan})
    T = save(pd.DataFrame(rows), "validity_power.csv"); show(T[(T.criterion == "hardship") & T.threshold.isin(["R0", "R2", "R2_50"])].drop(columns="criterion"), "power, hardship")
    show(T[(T.criterion == "cold_home") & (T.country == ALL)], "power, cold home")


def hidden(dev, L):
    rows = []
    for r in LINES:
        e = add(L[r]); med = e.groupby("country").cost.transform("median"); e["m2"] = (e.cost < 0.5 * med).astype(int)
        for c in ["HU + ES", "Hungary", "Spain"]:
            g = e[e.country.isin(["Hungary", "Spain"]) if c == "HU + ES" else e.country == c]; g = g[(g.li == 1) & g.cold_home.notna()]; lc = g[g.hc == 0]
            lo, hi = sm.stats.proportion_confint(lc.cold_home.sum(), len(lc), method="wilson"); cold = g[g.cold_home == 1]
            t = pd.crosstab(g.m2, g.cold_home).reindex(index=[0, 1], columns=[0, 1], fill_value=0); fi = stats.fisher_exact(t)
            rows.append({"threshold": r, "country": c, "n_low_income": len(g), "n_low_income_low_cost": len(lc), "cold_among_low_cost": int(lc.cold_home.sum()), "hidden_ep_share": lc.cold_home.mean(), "lo": lo, "hi": hi,
                         "cold_homes_missed_by_threshold": (cold.hc == 0).mean(), "m2_share_low_income": g.m2.mean(), "cold_among_m2": g.loc[g.m2 == 1, "cold_home"].mean(), "cold_among_not_m2": g.loc[g.m2 == 0, "cold_home"].mean(),
                         "cold_homes_found_by_m2": cold.m2.mean(), "m2_vs_cold_odds_ratio": fi[0], "m2_vs_cold_fisher_p": fi[1]})
        if r == "R0":
            for c in COUNTRIES:
                g = e[(e.country == c) & (e.li == 1)]; rows.append({"threshold": "M/2 only", "country": c, "n_low_income": len(g), "m2_share_low_income": g.m2.mean()})
    show(save(pd.DataFrame(rows), "hidden_ep.csv"), "hidden energy poverty")


if __name__ == "__main__":
    dev = load_dev(); L = all_labels(dev)
    coverage(dev); regress(L); paired(dev); power(L); hidden(dev, L)
