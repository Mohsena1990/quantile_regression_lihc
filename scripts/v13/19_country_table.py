"""Results per country with counts and intervals (target A, R0-R3): CatBoost with all six blocks and CatBoost with income only.
Point estimates are the country rows of main_metrics.csv (mean over the 3 CV repeats; checked below). 95% CI: percentile bootstrap of the
saved out-of-fold predictions, 1,000 replicates, households drawn within country and outcome class, so n, the number of high-cost
households and the prevalence stay fixed. Models are not refitted and the 20% to help is re-ranked in every replicate.
Fewer than 30 high-cost households: only the counts are given and status = "suppressed".
gain_*: all blocks minus income only on the same replicates. No correction for multiple comparisons."""
from common import *
from models import *
import pickle
from importlib import import_module
from joblib import Parallel, delayed
M5 = import_module("05_main_prediction"); B, SET = 1000, {"all blocks": "ALL", "income only": "I"}; V = ("auroc", "pr_auc", "lift_20")


def score(y, Z):
    return np.mean([(roc_auc_score(y, z), average_precision_score(y, z), budget_metrics(y, budget_select(z, .2))["recall"] / .2) for z in Z], axis=0)


def cell(r, c, y, Z):
    """Z: {name: 3 x n out-of-fold scores}; both models see the same replicates."""
    rng = np.random.default_rng(SEED); pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]; pt = {m: score(y, z) for m, z in Z.items()}; bs = {m: [] for m in Z}
    for _ in range(B):
        i = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
        for m, z in Z.items(): bs[m].append(score(y[i], z[:, i]))
    bs = {m: np.array(v) for m, v in bs.items()}; out = []
    for m in Z:
        row = {"threshold": r, "country": c, "model": m, "n_low_income": len(y), "n_high_cost": int(y.sum()), "prevalence": y.mean(), "status": "reported"}
        for j, v in enumerate(V): row.update({v: pt[m][j], f"{v}_lo": np.percentile(bs[m][:, j], 2.5), f"{v}_hi": np.percentile(bs[m][:, j], 97.5)})
        row["lift_20_max"] = min(5, 1 / y.mean())
        if m == "all blocks":
            d = bs[m] - bs["income only"]
            for j, v in enumerate(V): row.update({f"gain_{v}": pt[m][j] - pt["income only"][j], f"gain_{v}_lo": np.percentile(d[:, j], 2.5), f"gain_{v}_hi": np.percentile(d[:, j], 97.5)})
        out.append(row)
    return out


if __name__ == "__main__":
    L, P = pickle.load(open(CACHE / "labels.pkl", "rb")), pickle.load(open(CACHE / "oof.pkl", "rb")); jobs, rows = [], []
    for r in RSPEC:
        a = M5.target_frame(L, r, "A"); y = a.hc.to_numpy()
        for c in COUNTRIES:
            ix = np.where(a.country == c)[0]; yc = y[ix]
            if yc.sum() < MIN_POS: rows += [{"threshold": r, "country": c, "model": m, "n_low_income": len(ix), "n_high_cost": int(yc.sum()), "prevalence": yc.mean(), "status": "suppressed"} for m in SET]
            else: jobs.append(delayed(cell)(r, c, yc, {m: P[("A", r, s, "catboost")]["raw"][:, ix] for m, s in SET.items()}))
    T = pd.DataFrame([x for o in Parallel(n_jobs=N_JOBS)(jobs) for x in o] + rows); T["o"] = T.country.map({c: i for i, c in enumerate(COUNTRIES)}); T = T.sort_values(["threshold", "o", "model"]).drop(columns="o").reset_index(drop=True)
    M = pd.read_csv(OUT / "main_metrics.csv"); M = M[(M.target == "A") & (M.model == "catboost")].set_index(["line", "country", "set"])
    for x in T.itertuples():
        g = M.loc[(x.threshold, x.country, SET[x.model])]; assert (g.n, g.positives) == (x.n_low_income, x.n_high_cost)
        if x.status == "reported": assert np.allclose([x.auroc, x.pr_auc, x.lift_20], [g.auroc, g.pr_auc, g.recall_20 / .2]), "does not reproduce main_metrics.csv"
    save(T, "country_results.csv"); show(T[[c for c in T if not c.startswith("gain")]], "per country"); show(T[(T.model == "all blocks") & (T.status == "reported")][["threshold", "country"] + [c for c in T if c.startswith("gain")]], "all blocks minus income only")
