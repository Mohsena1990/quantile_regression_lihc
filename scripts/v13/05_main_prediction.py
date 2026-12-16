"""Task 5 (run): high cost among low-income households (target A, main) and among all households (target B).
18 information sets x 3 tuned models x 6 thresholds, repeated stratified 5-fold CV (3 repeats); out-of-fold log-odds, recalibrated
probabilities, chosen hyperparameters and training scores. Shapley: all 64 block subsets, 5 repeats (target A, fixed configuration).
Writes outputs/v13/cache/main.pkl and shapley.pkl; 05b_report.py makes the tables."""
from common import *
from models import *
import itertools, pickle, time
from joblib import Parallel, delayed
from sklearn.model_selection import RepeatedStratifiedKFold

FULL = tuple(ORDER)
SETS = {"I": ("I",), **{f"I+{b}": ("I", b) for b in "HDSRC"}, "I+H+D": ("I", "H", "D"), "I+H+D+S": ("I", "H", "D", "S"), "I+H+D+S+R": ("I", "H", "D", "S", "R"), "ALL": FULL,
        **{f"ALL-{b}": tuple(x for x in FULL if x != b) for b in "IHDSR"}, "ALL_placebo": FULL, "ALL-R_placebo": ("I", "H", "D", "S", "C"), "I+H_v12": ("I", "H")}
LINES = ["R0", "R1", "R2", "R3", "R2_50", "R3_50"]
REPS = 3
V12_H = {"children_share": "children_share_v12", "elderly_share": "elderly_share_v12", "elderly_alone": "elderly_alone_v12"}


def target_frame(L, r, tgt):
    e = L[r]
    return (e[e.li == 1] if tgt == "A" else e).reset_index(drop=True)


def splits(a, reps=REPS, seed=SEED):
    return list(RepeatedStratifiedKFold(n_splits=5, n_repeats=reps, random_state=seed).split(a, a.country + a.hc.astype(str)))


def source(a, name, rep):
    if "placebo" in name:
        return placebo_climate(a, SEED + 1000 + rep)
    if name == "I+H_v12":
        return a.assign(**{k: a[v] for k, v in V12_H.items()})
    return a


def task(r, tgt, a, i, tr, te, name, models=MODELS, tune=True):
    rep, k = divmod(i, 5); src = source(a, name, rep); y = a.hc.to_numpy(); strata = (a.country + a.hc.astype(str)).to_numpy()[tr]
    strata = np.where(pd.Series(strata).map(pd.Series(strata).value_counts()) < 3, "rare", strata); out = []
    for m in models:
        t = Tuned(m, src.iloc[tr], y[tr], feats(SETS[name]), SEED + 10 * rep + k, strata, tune)
        rt = t.raw(src.iloc[tr])
        out.append({"line": r, "target": tgt, "set": name, "model": m, "rep": rep, "fold": k, "te": te, "raw": t.raw(src.iloc[te]), "prob": t.proba(src.iloc[te]), "cut": t.cut,
                    "cfg": t.cfg, "trees": t.trees, "platt_slope": float(t.platt.coef_[0, 0]), "train_auroc": roc_auc_score(y[tr], rt), "train_ba": balanced_accuracy_score(y[tr], t.proba(src.iloc[tr]) >= t.cut)})
    return out


SUBSETS = [tuple(b for b in ORDER if b in c) for k in range(7) for c in itertools.combinations(ORDER, k)]


def shap_task(r, a, i, tr, te):
    y, out = a.hc.to_numpy(), []
    for m in ("logit", "catboost"):
        for s in SUBSETS:
            z = Model(m, *FIXED[m], SEED + i).fit(a.iloc[tr], y[tr], feats(s)).score(a.iloc[te])
            out.append({"line": r, "model": m, "i": i, "subset": s, "auroc": roc_auc_score(y[te], z), "ba": balanced_accuracy_score(y[te], _p(z) >= y[tr].mean())})
    return out


def _p(z):
    return 1 / (1 + np.exp(-z))


if __name__ == "__main__":
    dev = load_dev(); L = all_labels(dev); pickle.dump(L, open(CACHE / "labels.pkl", "wb"))
    if "--time" in sys.argv:
        for tgt in "AB":
            a = target_frame(L, "R2", tgt); tr, te = splits(a)[0]
            for m in MODELS:
                t = time.time(); o = task("R2", tgt, a, 0, tr, te, "ALL", (m,)); print(tgt, m, round(time.time() - t, 1), "s", round(roc_auc_score(a.hc.to_numpy()[te], o[0]["raw"]), 3), o[0]["cfg"], o[0]["trees"])
        raise SystemExit
    t0 = time.time(); res = []
    for tgt in "AB":
        for r in LINES:                                            # one cached part per target and threshold: a crash loses one part only
            part = CACHE / f"main_{tgt}_{r}.pkl"
            if not part.exists() or "--resume" not in sys.argv:
                a = target_frame(L, r, tgt); names = SETS if (tgt == "A" or r in RSPEC) else ["I", "ALL"]
                o = Parallel(n_jobs=N_JOBS)(delayed(task)(r, tgt, a, i, tr, te, name) for name in names for i, (tr, te) in enumerate(splits(a)))
                pickle.dump([x for q in o for x in q], open(part, "wb"))
            res += pickle.load(open(part, "rb")); print(tgt, r, round(time.time() - t0), "s", flush=True)
    pickle.dump(res, open(CACHE / "main.pkl", "wb"))
    jobs = [delayed(shap_task)(r, a, i, tr, te) for r in LINES[:5] for a in [target_frame(L, r, "A")] for i, (tr, te) in enumerate(splits(a, 5))]
    pickle.dump([x for o in Parallel(n_jobs=N_JOBS, verbose=1)(jobs) for x in o], open(CACHE / "shapley.pkl", "wb")); print("shapley", round(time.time() - t0), "s")
