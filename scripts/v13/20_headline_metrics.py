"""Headline table: target A, five countries pooled, R0-R3 and the need line at tau 0.50 (R2_50).
income only (rule)   lowest income bracket first, nothing fitted        income only (logit / CatBoost)   income block of 05_main_prediction
income + fuel (logit)   "income+fuel*" of 08_benchmarks                 all blocks (logit / CatBoost)    six blocks of 05_main_prediction
AUROC and PR-AUC: mean over the 15 test folds (5 x 3) with the Nadeau-Bengio t interval (df 14), as in main_metrics.csv. Lift: share reached
/ budget, help given within each country, mean over 3 repeats; 95% CI from 2,000 household bootstraps within country, as in benchmarks.csv.
PR-AUC of a lottery = prevalence, so pr_auc_ratio = 1 means no better than chance. Values that exist elsewhere are checked against it."""
from common import *
from models import *
import pickle
from importlib import import_module
M5, B8 = import_module("05_main_prediction"), import_module("08_benchmarks"); RATIO = 0.25
MODELS6 = {"income only (rule)": ("rule", "income"), "income only (logit)": ("I", "logit"), "income only (CatBoost)": ("I", "catboost"), "income + fuel (logit)": ("rule", "income+fuel*"), "all blocks (logit)": ("ALL", "logit"), "all blocks (CatBoost)": ("ALL", "catboost")}

if __name__ == "__main__":
    L, P = pickle.load(open(CACHE / "labels.pkl", "rb")), pickle.load(open(CACHE / "oof.pkl", "rb")); rows = []
    M = pd.read_csv(OUT / "main_metrics.csv"); M = M[(M.target == "A") & (M.country == ALL)].set_index(["line", "set", "model"]); K = pd.read_csv(OUT / "benchmarks.csv"); K = K[K.country == ALL].set_index(["line", "strategy", "budget"])
    for r in B8.LINES:
        a = M5.target_frame(L, r, "A"); y = a.hc.to_numpy(); S = B8.scores(r, a, P); te = [t for _, t in M5.splits(a)]; bi = B8.country_boot(a, SEED)
        for name, (s, m) in MODELS6.items():
            Z = S[m] if s == "rule" else P[("A", r, s, m)]["raw"]; row = {"threshold": r, "tau": TAU_HILLS if r == "R2_50" else TAU_MATCH, "model": name, "n_low_income": len(a), "n_high_cost": int(y.sum())}
            for v, f in (("auroc", roc_auc_score), ("pr_auc", average_precision_score)): q = nb_ttest([f(y[t], Z[i // 5, t]) for i, t in enumerate(te)], RATIO); row.update({v: q["diff"], f"{v}_lo": q["lo"], f"{v}_hi": q["hi"]})
            row.update({"prevalence": y.mean(), "pr_auc_ratio": row["pr_auc"] / y.mean()})
            for b in BUDGETS:
                w = np.mean([select_by_country(z, a.country, b) for z in Z], axis=0); d = [(w[i] * y[i]).sum() / y[i].sum() / b for i in bi]; n = int(b * 100); row.update({f"lift_{n}": (w * y).sum() / y.sum() / b, f"lift_{n}_lo": np.percentile(d, 2.5), f"lift_{n}_hi": np.percentile(d, 97.5), f"lift_{n}_max": min(1 / b, 1 / y.mean())})
                want = K.loc[(r, m, b)].recall if s == "rule" else M.loc[(r, s, m)][f"recall_{n}"]; assert np.isclose(row[f"lift_{n}"], want / b), (r, name, b)
            if s != "rule": g = M.loc[(r, s, m)]; assert np.allclose([row[k] for k in ("auroc", "auroc_lo", "auroc_hi", "pr_auc", "pr_auc_lo", "pr_auc_hi")], [g[k] for k in ("auroc", "auroc_lo", "auroc_hi", "pr_auc", "pr_auc_lo", "pr_auc_hi")]), (r, name)
            rows.append(row)
    T = save(pd.DataFrame(rows), "headline_metrics.csv"); show(T.drop(columns=["tau", "n_low_income"]), "headline", 2)
