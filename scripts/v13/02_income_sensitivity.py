"""Task 2: all labels and the main results under three income definitions (a bracket <= 3, b weighted bottom 30%, c equivalised income
below 60% of the national median). Cost thresholds at matched prevalence (20% of all households) throughout. Models: fixed configuration,
so differences come from the labels and not from tuning."""
from common import *
from models import *
import statsmodels.api as sm
import statsmodels.formula.api as smf
from importlib import import_module
from joblib import Parallel, delayed
M5 = import_module("05_main_prediction")


def task(d, r, a, i, tr, te):
    y, out = a.hc.to_numpy(), []
    for m in ("logit", "catboost"):
        for s in ("I", "ALL"):
            t = Tuned(m, a.iloc[tr], y[tr], feats(M5.SETS[s]), SEED + i, tune=False); out.append({"income": d, "threshold": r, "model": m, "set": s, "i": i, **metrics(y[te], t.raw(a.iloc[te]), t.proba(a.iloc[te]), t.cut, a.country.to_numpy()[te])})
    return out


if __name__ == "__main__":
    dev = load_dev(); L = {(d, r): label_frame(dev, r, income=d) for d in INCOME_DEFS for r in RSPEC}; jobs, rows = [], []
    for (d, r), e in L.items():
        a = e[e.li == 1].reset_index(drop=True); jobs += [delayed(task)(d, r, a, i, tr, te) for i, (tr, te) in enumerate(M5.splits(a))]
    F = pd.DataFrame([x for o in Parallel(n_jobs=N_JOBS)(jobs) for x in o])
    for (d, r), e in L.items():
        base = L[("a", r)]
        for c in [ALL] + COUNTRIES:
            g = e if c == ALL else e[e.country == c]; b = base.loc[g.index]; lo = g[(g.li == 1) & g.hardship.notna()]; row = {"income_definition": d, "definition": INCOME_DEFS[d], "threshold": r, "country": c, "n": len(g), "low_income_share": g.li.mean(), "low_income_share_weighted": np.average(g.li, weights=g.w),
                   "lihc_n": int((g.y4 == 3).sum()), "lihc_share": (g.y4 == 3).mean(), "lihc_share_weighted": np.average(g.y4 == 3, weights=g.w), "lihc_also_lihc_under_a": ((g.y4 == 3) & (b.y4 == 3)).sum() / max((g.y4 == 3).sum(), 1), "hardship_gap": lo.loc[lo.hc == 1, "hardship"].mean() - lo.loc[lo.hc == 0, "hardship"].mean()}
            if c == ALL:
                m = smf.glm("hardship ~ hc + C(inc) + C(country)", lo.assign(inc=lo.income_bracket.clip(upper=6).astype(int).astype(str)), family=sm.families.Binomial()).fit(cov_type="HC1"); row.update({"hardship_or": np.exp(m.params["hc"]), "or_lo": np.exp(m.conf_int().loc["hc", 0]), "or_hi": np.exp(m.conf_int().loc["hc", 1]), "wald_chi2_1": (m.params["hc"] / m.bse["hc"]) ** 2, "p": m.pvalues["hc"], "n_validity": len(lo)})
                for mod in ("logit", "catboost"):
                    q = F[(F.income == d) & (F.threshold == r) & (F.model == mod)]; f, s = q[q.set == "ALL"].set_index("i"), q[q.set == "I"].set_index("i"); x, y = nb_ttest(f.auroc, .25), nb_ttest(f.auroc - s.auroc, .25)
                    row.update({f"auroc_{mod}": x["diff"], f"auroc_{mod}_lo": x["lo"], f"auroc_{mod}_hi": x["hi"], f"gain_over_income_{mod}": y["diff"], f"gain_{mod}_lo": y["lo"], f"gain_{mod}_hi": y["hi"], f"gain_{mod}_df": y["df"], f"gain_{mod}_p": y["p"], f"pr_auc_{mod}": f.pr_auc.mean(), f"prevalence_{mod}": f.prevalence.mean(), f"recall20_{mod}": f.recall_20.mean(), f"precision20_{mod}": f.precision_20.mean()})
            rows.append(row)
    T = pd.DataFrame(rows)
    for m in ("logit", "catboost"): T[f"gain_{m}_p_holm"] = holm(T[f"gain_{m}_p"])
    T["p_holm"] = holm(T.p); save(T, "income_sensitivity.csv"); x = T[T.country == ALL]
    show(x[["income_definition", "threshold", "low_income_share_weighted", "lihc_n", "lihc_share", "lihc_also_lihc_under_a", "hardship_gap", "hardship_or", "or_lo", "or_hi", "p", "auroc_catboost", "gain_over_income_catboost", "gain_catboost_p_holm", "recall20_catboost"]], "three income definitions")
    print(T.pivot_table(index=["income_definition", "country"], columns="threshold", values="lihc_share", sort=False).round(3).to_string()); print(T[T.threshold == "R0"].pivot(index="country", columns="income_definition", values="low_income_share_weighted").round(3).to_string())
