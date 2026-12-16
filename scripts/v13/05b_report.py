"""Tasks 5 and 6 (tables): metrics, block tests, mechanical checks, Shapley shares, hyperparameters, overfitting, calibration."""
from common import *
from models import *
from models import _sig
import itertools, math, pickle
from collections import Counter
from importlib import import_module
M5 = import_module("05_main_prediction")
RATIO = 0.25                                                    # test / train size of 5-fold CV (Nadeau-Bengio)
STEP = {"I+H": "I", "I+H+D": "I+H", "I+H+D+S": "I+H+D", "I+H+D+S+R": "I+H+D+S", "ALL": "I+H+D+S+R"}
FAM = {"added to income": [(f"I+{b}", "I", BLOCK_NAME[b]) for b in "HDSRC"],
       "policy order": [(a, b, BLOCK_NAME[a[-1] if a != "ALL" else "C"]) for a, b in STEP.items()],
       "leave one block out": [("ALL", f"ALL-{b}" if b != "C" else "I+H+D+S+R", BLOCK_NAME[b]) for b in ORDER],
       "climate checks": [("ALL", "ALL_placebo", "Climate vs placebo, region known"), ("ALL-R", "ALL-R_placebo", "Climate vs placebo, region unknown"), ("ALL-R", "I+H+D+S", "Climate, region unknown")],
       "composition fix": [("I+H", "I+H_v12", "Household block, corrected vs v12 coding (Poland)")]}


def collect():
    L = pickle.load(open(CACHE / "labels.pkl", "rb")); res = pickle.load(open(CACHE / "main.pkl", "rb"))
    F, P = [], {}
    for o in res:
        a = M5.target_frame(L, o["line"], o["target"]); y = a.hc.to_numpy()[o["te"]]; key = (o["target"], o["line"], o["set"], o["model"])
        F.append({**dict(zip(("target", "line", "set", "model"), key)), "rep": o["rep"], "fold": o["fold"], **metrics(y, o["raw"], o["prob"], o["cut"], a.country.to_numpy()[o["te"]]),
                  "train_auroc": o["train_auroc"], "train_ba": o["train_ba"], "cfg": str(o["cfg"]), "trees": o["trees"], "platt_slope": o["platt_slope"]})
        for nm in ("raw", "prob"):
            P.setdefault(key, {"raw": np.full((M5.REPS, len(a)), np.nan), "prob": np.full((M5.REPS, len(a)), np.nan), "cut": a.hc.mean()})[nm][o["rep"], o["te"]] = o[nm]
    return L, pd.DataFrame(F), P


KEYS = ["auroc", "pr_auc", "ba", "brier"] + [f"{k}_{b}" for b in (10, 20, 30) for k in ("recall", "precision", "nonpoor_per_poor_found")]


def main_tables(L, F, P):
    rows = []
    for (t, r, s, m), g in F.groupby(["target", "line", "set", "model"]):
        a = M5.target_frame(L, r, t); y = a.hc.to_numpy()
        row = {"target": t, "line": r, "set": s, "model": m, "country": ALL, "n": len(a), "positives": int(y.sum()), "prevalence": y.mean(), "brier_of_prevalence": y.mean() * (1 - y.mean())}
        for v in ("auroc", "pr_auc", "ba", "brier"):
            ci = nb_ttest(g[v], RATIO); row.update({v: ci["diff"], f"{v}_lo": ci["lo"], f"{v}_hi": ci["hi"]})
        row["df"] = len(g) - 1
        o = P[(t, r, s, m)]; per = pd.DataFrame([metrics(y, o["raw"][k], o["prob"][k], o["cut"], a.country) for k in range(M5.REPS)]).mean()
        row.update({k: per[k] for k in KEYS[4:]}); row.update({"train_auroc": g.train_auroc.mean(), "train_ba": g.train_ba.mean()}); rows.append(row)
        for c in COUNTRIES:
            ix = np.where(a.country == c)[0]; yc = y[ix]; base = {"target": t, "line": r, "set": s, "model": m, "country": c, "n": len(ix), "positives": int(yc.sum()), "prevalence": yc.mean()}
            if yc.sum() < MIN_POS:
                rows.append({**base, "suppressed": True}); continue
            per = pd.DataFrame([metrics(yc, o["raw"][k, ix], o["prob"][k, ix], o["cut"]) for k in range(M5.REPS)]).mean()
            rows.append({**base, "suppressed": False, **{k: per[k] for k in KEYS}})
    T = save(pd.DataFrame(rows), "main_metrics.csv")
    x = T[(T.country == ALL) & T.set.isin(["I", "ALL"])]
    show(x[["target", "line", "set", "model", "positives", "prevalence", "auroc", "auroc_lo", "auroc_hi", "pr_auc", "ba", "brier", "brier_of_prevalence", "recall_20", "precision_20", "nonpoor_per_poor_found_20", "train_auroc"]], "main metrics")
    show(T[(T.country != ALL) & (T.set == "ALL") & (T.model == "catboost") & (T.target == "A")][["line", "country", "n", "positives", "suppressed", "auroc", "pr_auc", "ba", "recall_20", "precision_20"]], "target A by country, CatBoost")
    return T


def block_tests(F):
    G = F.set_index(["target", "line", "model", "set", "rep", "fold"]).sort_index(); rows = []
    for (t, r, m) in F[["target", "line", "model"]].drop_duplicates().itertuples(index=False):
        have = set(F[(F.target == t) & (F.line == r) & (F.model == m)].set)
        for fam, comps in FAM.items():
            for a, b, lab in comps:
                if a in have and b in have:
                    for v in ("auroc", "pr_auc", "ba"):
                        rows.append({"target": t, "line": r, "model": m, "family": fam, "block": lab, "a": a, "b": b, "metric": v, **nb_ttest((G.loc[(t, r, m, a), v] - G.loc[(t, r, m, b), v]).to_numpy(), RATIO)})
    T = pd.DataFrame(rows); T["p_holm"] = np.nan; T["p_tost_holm"] = np.nan
    for _, i in T.groupby(["target", "line", "model", "family", "metric"]).groups.items():
        T.loc[i, "p_holm"] = holm(T.loc[i, "p"]); T.loc[i, "p_tost_holm"] = holm(T.loc[i, "p_tost"])
    T["verdict"] = np.select([(T.p_holm < .05) & (T["diff"] > 0), (T.p_holm < .05) & (T["diff"] < 0), T.p_tost_holm < .05], ["gain", "loss", "adds nothing (equivalent within 0.02)"], "undecided")
    save(T, "block_tests.csv")
    x = T[(T.target == "A") & (T.metric == "auroc") & T.line.isin(list(RSPEC) + ["R2_50"])]
    x = x.assign(c=x["diff"].map("{:+.3f}".format) + x.verdict.map({"gain": " *", "loss": " -", "undecided": "", "adds nothing (equivalent within 0.02)": " ="}))
    print("\n== target A, AUROC differences (* Holm gain, - Holm loss, = equivalent within 0.02)"); print(x.pivot_table(index=["family", "block"], columns=["model", "line"], values="c", aggfunc="first").to_string())
    print(T[T.metric == "auroc"].groupby(["target", "verdict"]).size())
    c = []
    for (t, fam, lab), g in T[(T.metric == "auroc") & T.line.isin(RSPEC)].groupby(["target", "family", "block"]):
        k, n = int(((g.p < .05) & (g["diff"] > 0)).sum()), len(g)
        c.append({"target": t, "family": fam, "block": lab, "tests": n, "significant_gains_5pct": k, "gains_after_holm": int((g.verdict == "gain").sum()), "equivalent": int(g.verdict.str.startswith("adds").sum()),
                  "binomial_p_vs_2.5pct": stats.binomtest(k, n, 0.025, alternative="greater").pvalue})
    C = pd.DataFrame(c); C["note"] = "tests share households (4 thresholds x 3 models): the binomial p-value treats them as independent and is optimistic"
    show(save(C, "block_gain_counts.csv").drop(columns="note"), "counts of significant gains (nominal 5%)")
    return T


MECH = {("R0", "Dwelling"): "Larger homes cost more: the line ignores size, so floor area predicts high spending by construction of the threshold",
        ("R0", "Household"): "Larger households cost more: the line ignores household size", ("R1", "Income"): "The line is proportional to income: the lowest brackets exceed it by construction",
        ("R2", "Dwelling"): "Conditioned out: the need line already contains the dwelling variables, so a gain near 0 is expected", ("R2", "Household"): "Household size is conditioned out of the need line",
        ("R3", "Dwelling"): "Conditioned out of the need line", ("R3", "Household"): "Household size is conditioned out of the need line", ("R3", "Climate"): "Degree days are conditioned out of the need line"}


def mechanical(T):
    rows = []
    for (r, b), why in MECH.items():
        for m in MODELS:
            for tgt in "AB":
                q = T[(T.target == tgt) & (T.line == r) & (T.model == m) & (T.metric == "auroc")]
                if b == "Income": x = q[(q.family == "leave one block out") & (q.block == b)]
                else: x = q[(q.family == "added to income") & (q.block == b)]
                x = x.iloc[0]; rows.append({"threshold": r, "block": b, "expected_by_construction": "gain" if r in ("R0", "R1") else "about zero", "reason": why, "target": tgt, "model": m, "comparison": f"{x.a} - {x.b}",
                                            "auroc_diff": x["diff"], "lo": x.lo, "hi": x.hi, "p_holm": x.p_holm, "verdict": x.verdict, "use_in_paper": "construction check, not a finding"})
    show(save(pd.DataFrame(rows), "mechanical_checks.csv")[["threshold", "block", "expected_by_construction", "target", "model", "auroc_diff", "lo", "hi", "verdict"]], "mechanical checks")


def shapley():
    S = pd.DataFrame(pickle.load(open(CACHE / "shapley.pkl", "rb"))); rows = []
    for (r, m), g in S.groupby(["line", "model"]):
        for v in ("auroc", "ba"):
            V = g.pivot(index="i", columns="subset", values=v); phis = {}
            for b in ORDER:
                oth = [x for x in ORDER if x != b]; phi = 0
                for k in range(6):
                    for c in itertools.combinations(oth, k):
                        phi = phi + math.factorial(k) * math.factorial(5 - k) / 720 * (V[tuple(x for x in ORDER if x in c or x == b)] - V[tuple(x for x in ORDER if x in c)])
                phis[b] = phi
            phis["R+C"] = phis["R"] + phis["C"]; tot = (V[tuple(ORDER)] - V[()]).mean()
            for b, phi in phis.items():
                ci = nb_ttest(phi, RATIO); rows.append({"line": r, "model": m, "metric": v, "block": BLOCK_NAME.get(b, "Region + Climate (joint)"), "shapley": ci["diff"], "lo": ci["lo"], "hi": ci["hi"], "df": ci["df"], "p": ci["p"], "total_gain": tot, "share_of_gain": ci["diff"] / tot})
    T = save(pd.DataFrame(rows), "shapley_blocks.csv"); x = T[T.metric == "auroc"]
    print(x.assign(c=x.shapley.map("{:+.3f}".format) + " [" + x.lo.map("{:+.3f}".format) + "," + x.hi.map("{:+.3f}".format) + "]").pivot(index=["model", "block"], columns="line", values="c").to_string())


def tuning(F):
    grid = [{"model": m, "configuration": str(c), "grid": True} for m in MODELS for c in GRID[m]]
    x = F[F.set == "ALL"]; n = x.groupby(["target", "line", "model"]).size().iloc[0]
    T = x.groupby(["target", "line", "model", "cfg"]).agg(times_chosen=("fold", "size"), mean_trees=("trees", "mean"), platt_slope=("platt_slope", "median")).reset_index().rename(columns={"cfg": "configuration"})
    T["outer_folds"] = n; save(T, "hyperparameters.csv"); save(pd.DataFrame(grid), "hyperparameter_grid.csv")
    show(T[T.target == "A"], "chosen hyperparameters, full set, target A")
    o = x.groupby(["target", "line", "model"])[["train_auroc", "auroc", "train_ba", "ba"]].mean().reset_index(); o["gap_auroc"], o["gap_ba"] = o.train_auroc - o.auroc, o.train_ba - o.ba
    o["v12_note"] = "v12 XGBoost: train balanced accuracy 0.96-0.99 against 0.61-0.70 in test (four classes)"; show(save(o, "overfitting.csv").drop(columns="v12_note"), "training against test scores")


def calibration(L, P):
    import statsmodels.api as sm
    rows, curve = [], []
    for (t, r, s, m), o in P.items():
        if s != "ALL" or r not in RSPEC: continue
        y = M5.target_frame(L, r, t).hc.to_numpy()
        for nm, p in (("before", _sig(o["raw"])), ("after Platt", o["prob"])):
            q = np.clip(p.mean(0), 1e-4, 1 - 1e-4); lo = np.log(q / (1 - q)); f = sm.GLM(y, sm.add_constant(lo), family=sm.families.Binomial()).fit()
            b = pd.qcut(q, 10, duplicates="drop"); g = pd.DataFrame({"q": q, "y": y}).groupby(b, observed=True).agg(q=("q", "mean"), y=("y", "mean"), n=("y", "size"))
            rows.append({"target": t, "line": r, "model": m, "probabilities": nm, "brier": np.mean((q - y) ** 2), "brier_of_prevalence": y.mean() * (1 - y.mean()), "brier_skill": 1 - np.mean((q - y) ** 2) / (y.mean() * (1 - y.mean())),
                         "log_loss": log_loss(y, q), "calibration_intercept": f.params[0], "calibration_slope": f.params[1], "slope_lo": f.conf_int()[1, 0], "slope_hi": f.conf_int()[1, 1], "ece_10": (g.n * (g.q - g.y).abs()).sum() / g.n.sum()})
            curve += [{"target": t, "line": r, "model": m, "probabilities": nm, "bin": i, "mean_predicted": a.q, "observed": a.y, "n": a.n} for i, a in enumerate(g.itertuples())]
    T = save(pd.DataFrame(rows), "calibration.csv"); show(T[T.target == "A"], "calibration"); Q = save(pd.DataFrame(curve), "reliability_curves.csv")
    plt = style(); fig, ax = plt.subplots(1, 4, figsize=(7.0, 2.5), sharex=True, sharey=True); cm = {"logit": "#7f7f7f", "catboost": "#2a78d6", "xgboost": "#eda100"}
    for a, r in zip(ax, RSPEC):
        a.plot([0, .6], [0, .6], color="#555", lw=.8, ls=":")
        for m in MODELS:
            x = Q[(Q.target == "A") & (Q.line == r) & (Q.model == m) & (Q.probabilities == "after Platt")]; a.plot(x.mean_predicted, x.observed, marker="o", ms=3, lw=1.3, color=cm[m], label={"logit": "Logit", "catboost": "CatBoost", "xgboost": "XGBoost"}[m])
        a.set_title(RNAME[r].replace("R3 need line + climate", "R3 need + climate")); a.set_xlabel("predicted"); a.set_xlim(0, .62); a.set_ylim(0, .7)
    ax[0].set_ylabel("observed share"); fig.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False); fig.tight_layout(rect=(0, .1, 1, 1)); save_fig(fig, "fig_reliability"); plt.close(fig)


if __name__ == "__main__":
    L, F, P = collect(); F.to_pickle(CACHE / "folds.pkl"); pickle.dump(P, open(CACHE / "oof.pkl", "wb"))
    main_tables(L, F, P); T = block_tests(F); mechanical(T); shapley(); tuning(F); calibration(L, P)
