"""Task 6: interventional SHAP of the full CatBoost model on the LOG-ODDS scale, exact over blocks.
A block's SHAP value is its Shapley value when blocks outside the coalition are replaced by a background sample of training
households (interventional expectation). All variables of a block are switched together, so collinearity INSIDE a block does not
matter; collinearity BETWEEN region and climate still does (climate is constant within a climate region): their split is
arbitrary and the joint value is the one to read. Held-out households of one 5-fold CV, target A."""
from common import *
from models import *
import itertools, math, pickle
from importlib import import_module
from joblib import Parallel, delayed
M5 = import_module("05_main_prediction")
PLAYERS = {"country": ["country"], **{b: BLOCKS[b] for b in ORDER}}
BG = 40


def fold(r, a, i, tr, te):
    y = a.hc.to_numpy(); m = Model("catboost", *FIXED["catboost"], SEED + i).fit(a.iloc[tr], y[tr], feats(ORDER))
    bg = a.iloc[np.random.default_rng(SEED + i).choice(tr, BG, replace=False)]; X, n, names = a.iloc[te], len(te), list(PLAYERS)
    R = pd.concat([X] * BG, ignore_index=True); Z = bg.iloc[np.repeat(np.arange(BG), n)].reset_index(drop=True); v = {}
    for k in range(len(names) + 1):
        for c in itertools.combinations(names, k):
            F = Z[feats(ORDER)].copy()
            for p in c: F[PLAYERS[p]] = R[PLAYERS[p]]
            v[c] = m.score(F).reshape(BG, n).mean(0)
    P, out = len(names), {}
    for p in names:
        oth = [q for q in names if q != p]
        out[p] = sum(math.factorial(len(c)) * math.factorial(P - len(c) - 1) / math.factorial(P) * (v[tuple(q for q in names if q in c or q == p)] - v[c]) for k in range(P) for c in itertools.combinations(oth, k))
    S = pd.DataFrame(out); assert np.allclose(S.sum(1), v[tuple(names)] - v[()], atol=1e-6)                                     # efficiency
    return S.assign(line=r, household=te, country_name=X.country.to_numpy())


if __name__ == "__main__":
    L = pickle.load(open(CACHE / "labels.pkl", "rb")); jobs = []
    for r in ("R0", "R1", "R2", "R3", "R2_50"):
        a = M5.target_frame(L, r, "A"); jobs += [delayed(fold)(r, a, i, tr, te) for i, (tr, te) in enumerate(M5.splits(a, 1))]
    S = pd.concat(Parallel(n_jobs=N_JOBS)(jobs)); names = list(PLAYERS); rows = []
    for (r, g) in S.groupby("line"):
        for c in COUNTRIES + [ALL]:
            x = g if c == ALL else g[g.country_name == c]; tot = x[names].abs().mean().sum()
            for p in names + ["R+C"]:
                s = x["R"] + x["C"] if p == "R+C" else x[p]
                rows.append({"line": r, "country": c, "block": {"country": "Country", "R+C": "Region + Climate (joint)"}.get(p, BLOCK_NAME.get(p)), "mean_abs_shap_log_odds": s.abs().mean(), "share_of_total": s.abs().mean() / tot,
                             "corr_region_climate": x[["R", "C"]].corr().iloc[0, 1], "scale": "log-odds", "background": f"{BG} training households, interventional"})
    T = save(pd.DataFrame(rows), "shap_blocks.csv"); print(T[T.country == ALL].pivot(index="block", columns="line", values="mean_abs_shap_log_odds").round(3).to_string())
    d = load_dev(); lin = []
    for c, g in d.groupby("country"):
        for v in BLOCKS["C"]:
            m = g.groupby("region")[v].transform("mean"); lin.append({"country": c, "climate_variable": v, "r2_explained_by_NUTS2_dummies": 1 - ((g[v] - m) ** 2).sum() / ((g[v] - g[v].mean()) ** 2).sum() if g[v].std() > 0 else np.nan})
    T = save(pd.DataFrame(lin), "region_climate_collinearity.csv"); print(T.pivot(index="climate_variable", columns="country", values="r2_explained_by_NUTS2_dummies").round(2).to_string())
