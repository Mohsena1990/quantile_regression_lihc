"""Task 8: can simple rules do what the model does? Low-income households of each country, budgets of 10 / 20 / 30% of them.
random            expected result of a lottery among low-income households
income            lowest income bracket first
scheme rule       income + household type, as support schemes do: more of {65+, children, single parent} first, then lower bracket.
                  (Disability is not asked in ENABLE.EU and cannot be included.)
income+type*      the same variables, weights learned by logistic regression;  income+fuel* the same with the main heating fuel
tree (depth 3)    decision tree on income bracket, heating fuel, area type, country;  points  rounded logistic score on the same inputs
full model        CatBoost, all six blocks (05_main_prediction.py), same folds
Leakage = share of the helped households that are not energy poor (1 - precision)."""
from common import *
from models import *
import pickle
from importlib import import_module
from sklearn.tree import DecisionTreeClassifier, export_text
M5 = import_module("05_main_prediction")
LINES, B = ["R0", "R1", "R2", "R3", "R2_50"], 2000
FUEL = {"electricity": "electricity", "district_heating": "district heating", "gas_lpg": "gas", "wood": "wood", "coal_coke": "coal", "pellets": "wood", "fuel_oil": "oil"}
GROUPS = {"rural": "rural", "urban": "urban", "pensioner_hh": "household with 65+", "single_parent": "single parent", "children_hh": "household with children", "no_vuln": "none of these types"}
NAMES = ["random", "income", "scheme rule", "income+type*", "income+fuel*", "tree (depth 3)", "points", "full model"]


def simple_x(a):
    f = a.primary_heating_fuel.map(FUEL).fillna("other / none")
    x = pd.DataFrame({"income bracket": a.income_bracket.astype(float)})
    for v in ("gas", "electricity", "district heating", "wood", "coal", "oil"): x[f"heats with {v}"] = (f == v).astype(float)
    x["village or countryside"] = a.rural.fillna(0).astype(float); x["big city"] = (a.area_type <= 2).astype(float)
    for c in COUNTRIES[1:]: x[c] = (a.country == c).astype(float)
    return x


def tree(): return DecisionTreeClassifier(max_depth=3, min_samples_leaf=30, random_state=SEED)


def points(x, y):
    m = LogisticRegression(C=0.3, max_iter=2000).fit(x, y); return np.round(m.coef_[0] / 0.25).astype(int)          # one point = 0.25 log-odds


def scores(r, a, P):
    y, X, out = a.hc.to_numpy(), simple_x(a), {n: np.zeros((3, len(a))) for n in NAMES}
    out["income"][:] = -a.income_bracket; out["scheme rule"][:] = 100 * (a.pensioner_hh + a.children_hh + a.single_parent) - a.income_bracket
    d = a.assign(fuel_c=a.primary_heating_fuel.map(FUEL).fillna("other") + "_" + a.country, bracket_c=a.income_bracket.astype(int).astype(str))
    for i, (tr, te) in enumerate(M5.splits(a)):
        k = i // 5
        for n, fs in (("income+type*", ["country", "bracket_c", "pensioner_hh", "children_hh", "single_parent"]), ("income+fuel*", ["country", "bracket_c", "fuel_c"])):
            out[n][k, te] = Model("logit", dict(C=0.3), 0, SEED).fit(d.iloc[tr], y[tr], fs).score(d.iloc[te])
        out["tree (depth 3)"][k, te] = tree().fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]; out["points"][k, te] = X.iloc[te].to_numpy() @ points(X.iloc[tr], y[tr])
    out["full model"] = P[("A", r, "ALL", "catboost")]["raw"]
    return out


def country_boot(a, seed):
    rng = np.random.default_rng(seed); pos = [np.where(a.country == c)[0] for c in COUNTRIES]
    return [np.concatenate([p[rng.integers(0, len(p), len(p))] for p in pos]) for _ in range(B)]


def main():
    L = pickle.load(open(CACHE / "labels.pkl", "rb")); P = pickle.load(open(CACHE / "oof.pkl", "rb")); rows, tests, fair, rules = [], [], [], []
    for r in LINES:
        a = M5.target_frame(L, r, "A"); y = a.hc.to_numpy().astype(float); S = scores(r, a, P); bi = country_boot(a, SEED); sel = {}
        for b in BUDGETS:
            for n in NAMES:
                s = np.mean([select_by_country(S[n][k], a.country, b) for k in range(3)], axis=0); sel[(n, b)] = s
                for c in [ALL] + COUNTRIES:
                    ix = np.arange(len(a)) if c == ALL else np.where(a.country == c)[0]; m = budget_metrics(y[ix], s[ix]); row = {"line": r, "budget": b, "strategy": n, "country": c, "n_low_income": len(ix), "energy_poor": int(y[ix].sum()), "helped": s[ix].sum(), "suppressed": y[ix].sum() < MIN_POS}
                    if not row["suppressed"]: row.update({**m, "leakage": 1 - m["precision"]})
                    if c == ALL:
                        bs = np.array([[(s[i] * y[i]).sum() / y[i].sum(), (s[i] * y[i]).sum() / s[i].sum()] for i in bi]); row.update({"recall_lo": np.percentile(bs[:, 0], 2.5), "recall_hi": np.percentile(bs[:, 0], 97.5), "precision_lo": np.percentile(bs[:, 1], 2.5), "precision_hi": np.percentile(bs[:, 1], 97.5)})
                    rows.append(row)
            for n in NAMES[:-1]:
                f, s = sel[("full model", b)], sel[(n, b)]; d = np.array([((f[i] - s[i]) * y[i]).sum() / y[i].sum() for i in bi]); e = ((f - s) * y).sum() / y.sum()
                tests.append({"line": r, "budget": b, "comparison": f"full model - {n}", "recall_diff": e, "lo": np.percentile(d, 2.5), "hi": np.percentile(d, 97.5), "p": 2 * stats.norm.sf(abs(e) / d.std(ddof=1))})
        vul = (a.pensioner_hh + a.children_hh + a.single_parent) > 0
        G = {"rural": a.rural == 1, "urban": a.rural == 0, "pensioner_hh": a.pensioner_hh == 1, "single_parent": a.single_parent == 1, "children_hh": a.children_hh == 1, "no_vuln": ~vul}
        for n in ("income", "scheme rule", "tree (depth 3)", "full model"):
            s = sel[(n, 0.20)]
            for g, mask in G.items():
                m = mask.to_numpy(); pos, neg = y[m].sum(), (1 - y[m]).sum(); rest = ~m
                fnr = lambda i, q: 1 - (s[i] * y[i])[q[i]].sum() / max(y[i][q[i]].sum(), 1e-9); every = np.arange(len(a)); d = [fnr(i, m) - fnr(i, rest) for i in bi]
                fair.append({"line": r, "budget": 0.20, "strategy": n, "group": GROUPS[g], "n": int(m.sum()), "energy_poor": int(pos), "share_energy_poor": y[m].mean(), "share_helped": s[m].mean(), "suppressed": pos < MIN_POS,
                             **({} if pos < MIN_POS else {"missed_rate_fnr": fnr(every, m), "wrongly_helped_rate_fpr": (s * (1 - y))[m].sum() / neg, "leakage": 1 - (s * y)[m].sum() / s[m].sum(), "fnr_minus_everyone_else": fnr(every, m) - fnr(every, rest), "lo": np.percentile(d, 2.5), "hi": np.percentile(d, 97.5)})})
        X = simple_x(a); t = tree().fit(X, a.hc); rules += [f"=== {r}: decision tree, depth 3 (fitted on all {len(a)} low-income development households)", export_text(t, feature_names=list(X.columns), show_weights=True, decimals=1)]
        p = points(X, a.hc); rules += [f"--- {r}: points score (1 point = 0.25 log-odds; compare households within a country)", "\n".join(f"{v:+d}  {n}" + (" (per bracket)" if n == "income bracket" else "") for n, v in zip(X.columns, p) if v and n not in COUNTRIES), ""]
    R = save(pd.DataFrame(rows), "benchmarks.csv"); T = pd.DataFrame(tests); T["p_holm"] = np.nan
    for _, i in T.groupby(["line", "budget"]).groups.items(): T.loc[i, "p_holm"] = holm(T.loc[i, "p"])
    save(T, "benchmark_tests.csv"); F = save(pd.DataFrame(fair), "fairness.csv"); (OUT / "scorecard_rules.txt").write_text("\n".join(rules)); x = R[R.country == ALL]
    print("\nrecall"); print(x.pivot_table(index="strategy", columns=["line", "budget"], values="recall", sort=False).round(2).to_string()); print("\nprecision"); print(x.pivot_table(index="strategy", columns=["line", "budget"], values="precision", sort=False).round(2).to_string())
    show(T[T.budget == .2], "full model against each rule, recall at 20%"); show(F[F.strategy.isin(["full model", "scheme rule"]) & F.line.isin(["R0", "R2", "R2_50"])].drop(columns=["budget", "suppressed"]), "error rates by subgroup"); print("\n".join(rules[4:8]))
    plt = style(); fig, ax = plt.subplots(1, 4, figsize=(7.0, 3.5), sharey=True); lab = {"income+type*": "income + type (fitted)", "income+fuel*": "income + fuel (fitted)", "scheme rule": "scheme rule (income + type)"}
    for q, r in zip(ax, ["R0", "R1", "R2", "R3"]):
        g = x[(x.line == r) & (x.budget == .2)].set_index("strategy").loc[NAMES[::-1]]; yy = np.arange(len(g))
        q.hlines(yy, 100 * g.recall_lo, 100 * g.recall_hi, color="#9aa", lw=1.4); q.scatter(100 * g.recall, yy, color=["#2a78d6" if n == "full model" else "#444" for n in g.index], s=22, zorder=3); q.axvline(20, color="#999", lw=.8, ls=":")
        q.set_title(RNAME[r].replace("R3 need line + climate", "R3 need + climate")); q.set_yticks(yy, [lab.get(n, n) for n in g.index]); q.set_xlim(0, 65)
    fig.supxlabel("energy-poor households reached (%), helping 20% of low-income households", fontsize=9); fig.tight_layout(); save_fig(fig, "fig_benchmarks"); plt.close(fig)


if __name__ == "__main__":
    main()
