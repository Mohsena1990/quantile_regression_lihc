"""What the correction of the Polish S1 columns changes.
(1) need-line inputs; (2) the S1 column order of every country tested against all 720 orders; (3) Polish household variables before and
after; (4) results of the household block in Poland with v12 and corrected coding (same folds, paired household bootstrap)."""
from common import *
from models import *
import itertools, pickle
from importlib import import_module
from lib.identification.lines import NEED_CLIM, NEED_NOCLIM
M5 = import_module("05_main_prediction")


def orders():
    from lib.identification.data import load_development_frame
    r = load_development_frame(); X = r[S1].apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy(); d = load_dev(); a = r.respondent_age; rows = []
    same = (r.set_index("UID").household_size.fillna(-1) == d.set_index("UID").household_size.fillna(-1)).all()
    save(pd.DataFrame([{"check": "household variables in need line R2", "result": ", ".join(NEED_NOCLIM)}, {"check": "added in R3", "result": ", ".join(x for x in NEED_CLIM if x not in NEED_NOCLIM)},
                       {"check": "any age or sex composition variable in a need line", "result": bool(set(NEED_CLIM) & set(BLOCKS["H"]) - {"household_size"})}, {"check": "household_size identical before and after the fix (all households)", "result": bool(same)}]), "need_line_inputs.csv"); assert same
    band = np.where(a < 18, 0, np.where(a <= 65, 1, 2)); cell = np.where(r.gender == "Female", 0, 3) + band; ok = (a.notna() & r.gender.notna() & ~a.between(64, 67)).to_numpy(); P = list(itertools.permutations(range(6))); cb, am = tuple(range(6)), (0, 2, 4, 1, 3, 5)
    for c in COUNTRIES:
        i = np.where(ok & (r.country == c).to_numpy())[0]; fit = {p: np.mean(X[i, np.array(p)[cell[i]]] > 0) for p in P}; rank = sorted(P, key=fit.get, reverse=True); sw = (cell[i] + 3) % 6
        own, opp = X[i, cell[i]] > 0, X[i, sw] > 0; one = X[i].sum(1) == 1
        rows.append({"country": c, "respondents_tested": len(i), "fit_codebook_order": fit[cb], "rank_of_codebook_order": rank.index(cb) + 1, "best_order": " ".join(S1[j] for j in rank[0]), "fit_best_order": fit[rank[0]], "fit_second_best": fit[rank[1]], "fit_gender_swapped_order": fit[(3, 4, 5, 0, 1, 2)], "fit_age_major_order": fit[am],
                     "fit_own_age_band_either_gender": np.mean(own | opp), "only_opposite_gender_present": np.mean(~own & opp), "one_person_households": int(one.sum()), "one_person_fit": own[one].mean(), "one_person_opposite_gender": (opp & ~own)[one].mean(), "verdict": "age-major order, corrected" if c == "Poland" else "codebook order"})
    show(save(pd.DataFrame(rows), "s1_order_check.csv"), "S1 order, 720 candidate orders")


def effect():
    d = load_dev(); p = d[d.country == "Poland"]; rows = []
    for v in ("children_count", "working_age_count", "elderly_count", "children_share", "elderly_share", "elderly_alone"): rows.append({"variable": v, "v12_mean": p[f"{v}_v12"].mean(), "v13_mean": p[v].mean(), "households_changed": (p[f"{v}_v12"].fillna(-1) != p[v].fillna(-1)).mean()})
    from lib.features.income import equivalence_scale, income_eur
    old = income_eur(p.income_bracket, p.country, equivalence_scale(p.working_age_count_v12 + p.elderly_count_v12, p.children_count_v12)).income_eur_equiv; cut = .6 * national_median()["Poland"]; k = old.notna() & p.income_eur_equiv.notna()
    rows.append({"variable": "low income under definition c (equivalised < 60% of median)", "v12_mean": (old[k] < cut).mean(), "v13_mean": (p.income_eur_equiv[k] < cut).mean(), "households_changed": ((old[k] < cut) != (p.income_eur_equiv[k] < cut)).mean()}); show(save(pd.DataFrame(rows), "poland_composition_variables.csv"), "Polish household variables")
    L, P, rows = pickle.load(open(CACHE / "labels.pkl", "rb")), pickle.load(open(CACHE / "oof.pkl", "rb")), []
    for t in "AB":
        for r in (M5.LINES if t == "A" else list(RSPEC)):
            a = M5.target_frame(L, r, t); ix = np.where(a.country == "Poland")[0]; y = a.hc.to_numpy()[ix]
            for m in MODELS:
                g = lambda s, i=slice(None): np.mean([roc_auc_score(y[i], P[(t, r, s, m)]["raw"][k, ix][i]) for k in range(3)]); rng = np.random.default_rng(SEED); bi = [b for b in (rng.integers(0, len(y), len(y)) for _ in range(1000)) if 0 < y[b].sum() < len(y)]; B = {s: np.array([g(s, b) for b in bi]) for s in ("I", "I+H", "I+H_v12")}; row = {"target": t, "line": r, "model": m, "n_poland": len(y), "positives": int(y.sum()), "auroc_income": g("I"), "auroc_household_v12": g("I+H_v12"), "auroc_household_v13": g("I+H")}
                for nm, x, z in (("gain_v12", "I+H_v12", "I"), ("gain_v13", "I+H", "I"), ("v13_minus_v12", "I+H", "I+H_v12")): e, q = g(x) - g(z), B[x] - B[z]; row.update({nm: e, f"{nm}_lo": np.percentile(q, 2.5), f"{nm}_hi": np.percentile(q, 97.5), f"{nm}_p": 2 * stats.norm.sf(abs(e) / q.std(ddof=1))})
                rows.append(row)
    T = pd.DataFrame(rows)
    for nm in ("gain_v12", "gain_v13", "v13_minus_v12"):
        T[f"{nm}_p_holm"] = np.nan
        for _, i in T.groupby(["target", "model"]).groups.items(): T.loc[i, f"{nm}_p_holm"] = holm(T.loc[i, f"{nm}_p"])
    show(save(T, "poland_household_block.csv")[["target", "line", "model", "positives", "auroc_income", "auroc_household_v12", "auroc_household_v13", "gain_v12", "gain_v13", "v13_minus_v12", "v13_minus_v12_lo", "v13_minus_v12_hi", "v13_minus_v12_p_holm"]], "household block in Poland, v12 against corrected coding")


if __name__ == "__main__":
    orders()
    if "--orders-only" not in sys.argv: effect()
