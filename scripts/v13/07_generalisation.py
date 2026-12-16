"""Task 7: unseen regions (grouped CV), unseen countries, pooled against country-specific training, stability of the selected block set.
Target A; fixed configurations (models.FIXED). Regions are held out at NUTS2, so neither the region dummy nor the NUTS3 climate regions
inside it occur in training."""
from common import *
from models import *
from models import _sig
import itertools, pickle
from importlib import import_module
from joblib import Parallel, delayed
M5 = import_module("05_main_prediction")
BASE = feats("IHDS"); CL = BLOCKS["C"]
GSETS = {"no region, no climate": BASE, "real climate": BASE + CL, "placebo climate": BASE + CL, "region dummies + area type": BASE + BLOCKS["R"], "area type only": BASE + ["area_type"]}
N_PLACEBO, GREPS, B = 20, 5, 2000
KIND = ("logit", "catboost", "xgboost")


def region_folds(a, seed):
    rng, f = np.random.default_rng(seed), np.zeros(len(a), int)
    for _, g in a.groupby("country"):
        regs = rng.permutation(sorted(g.region.unique())); start = rng.integers(5)
        f[g.index] = g.region.map({r: (start + j) % 5 for j, r in enumerate(regs)})
    return f


def gtask(r, a, scheme, rep, k, tr, te):
    y, out = a.hc.to_numpy(), []
    for m in KIND:
        for s, fs in GSETS.items():
            if s != "placebo climate":
                out.append((r, scheme, m, s, rep, k, te, _sig(Model(m, *FIXED[m], SEED + rep).fit(a.iloc[tr], y[tr], fs).score(a.iloc[te]))))
            else:
                z = []
                for d in range(N_PLACEBO):
                    p = placebo_climate(a, SEED + 5000 + 100 * rep + d); z.append(_sig(Model(m, *FIXED[m], SEED + rep).fit(p.iloc[tr], y[tr], fs).score(p.iloc[te])))
                out.append((r, scheme, m, s, rep, k, te, np.array(z)))
    return out


def grouped(L):
    jobs = []
    for r in RSPEC:
        a = M5.target_frame(L, r, "A")
        for rep in range(GREPS):
            f = region_folds(a, SEED + rep); jobs += [delayed(gtask)(r, a, "unseen regions", rep, k, np.where(f != k)[0], np.where(f == k)[0]) for k in range(5)]
        jobs += [delayed(gtask)(r, a, "random folds", i // 5, i % 5, tr, te) for i, (tr, te) in enumerate(M5.splits(a, GREPS))]
    O = {}
    for o in Parallel(n_jobs=N_JOBS)(jobs):
        for r, sch, m, s, rep, k, te, z in o:
            n = len(M5.target_frame(L, r, "A")); key = (r, sch, m, s)
            if key not in O: O[key] = np.full((GREPS, N_PLACEBO if z.ndim == 2 else 1, n), np.nan)
            O[key][rep][:, te] = z
    rows, cmp_ = [], []
    for r in RSPEC:
        a = M5.target_frame(L, r, "A"); y = a.hc.to_numpy(); bi = cluster_boot_indices(a, "region", B, SEED)
        for sch in ("unseen regions", "random folds"):
            for m in KIND:
                auc = {}
                for s in GSETS:
                    q = O[(r, sch, m, s)]; pt = np.mean([roc_auc_score(y, q[i, j]) for i in range(q.shape[0]) for j in range(q.shape[1])])
                    mean = q.mean(0)                                                       # over repeats; one row per placebo draw
                    auc[s] = np.array([[roc_auc_score(y[i], z[i]) for z in mean[:5]] for i in bi]).mean(1); se_pt = np.mean([roc_auc_score(y, z) for z in mean[:5]])
                    rows.append({"line": r, "scheme": sch, "model": m, "set": s, "auroc": pt, "lo": np.percentile(auc[s], 2.5), "hi": np.percentile(auc[s], 97.5), "auroc_repeat_averaged": se_pt, "regions": a.region.nunique(), "n": len(a)})
                    auc[s + "_pt"] = se_pt
                for x, z in (("real climate", "placebo climate"), ("real climate", "no region, no climate"), ("region dummies + area type", "no region, no climate"), ("area type only", "no region, no climate"), ("real climate", "region dummies + area type")):
                    d = auc[x] - auc[z]; e = auc[x + "_pt"] - auc[z + "_pt"]; se = d.std(ddof=1)
                    cmp_.append({"line": r, "scheme": sch, "model": m, "comparison": f"{x} - {z}", "diff": e, "lo": np.percentile(d, 2.5), "hi": np.percentile(d, 97.5), "p": 2 * stats.norm.sf(abs(e) / se), "p_tost": max(stats.norm.sf((e + DELTA) / se), stats.norm.cdf((e - DELTA) / se)),
                                 "inference": f"region-clustered bootstrap, B={B}, {a.region.nunique()} NUTS2 regions"})
    save(pd.DataFrame(rows), "leave_region_out.csv"); C = pd.DataFrame(cmp_); C["p_holm"] = np.nan
    for _, i in C.groupby(["scheme", "model", "comparison"]).groups.items(): C.loc[i, "p_holm"] = holm(C.loc[i, "p"])
    save(C, "leave_region_out_tests.csv"); T = pd.DataFrame(rows)
    print(T.pivot_table(index=["scheme", "model", "set"], columns="line", values="auroc").round(3).to_string())
    print(C.assign(c=C["diff"].map("{:+.3f}".format) + " (" + C.p_holm.map("{:.2f}".format) + ")").pivot_table(index=["scheme", "comparison"], columns=["model", "line"], values="c", aggfunc="first").to_string())


def loco_task(r, tgt, a, c, m):
    tr, te = np.where(a.country != c)[0], np.where(a.country == c)[0]; y = a.hc.to_numpy(); out = []
    for s, fs in (("income only", ["income_bracket"]), ("full", [f for f in feats(ORDER) if f not in ("country", "region")])):
        t = Tuned(m, a.iloc[tr], y[tr], fs, SEED, tune=False); z = t.raw(a.iloc[te]); pos = int(y[te].sum()); row = {"line": r, "target": tgt, "model": m, "test_country": c, "set": s, "n_test": len(te), "positives": pos, "suppressed": pos < MIN_POS}
        if pos >= MIN_POS:
            rng = np.random.default_rng(SEED); bs = [roc_auc_score(y[te][i], z[i]) for i in (rng.integers(0, len(te), len(te)) for _ in range(1000)) if 0 < y[te][i].sum() < len(te)]
            row.update({**metrics(y[te], z, t.proba(a.iloc[te]), t.cut), "auroc_lo": np.percentile(bs, 2.5), "auroc_hi": np.percentile(bs, 97.5)})
        out.append(row)
    return out


def ctask(r, a, i, tr, te):
    y, out = a.hc.to_numpy(), []
    for m in ("logit", "catboost"):
        out.append((r, m, "pooled", i, te, Tuned(m, a.iloc[tr], y[tr], feats(ORDER), SEED + i, tune=False).proba(a.iloc[te])))
        for c in COUNTRIES:
            t1, t2 = tr[a.country.to_numpy()[tr] == c], te[a.country.to_numpy()[te] == c]
            if y[t1].sum() >= 9: out.append((r, m, "country only", i, t2, Tuned(m, a.iloc[t1].reset_index(drop=True), y[t1], [f for f in feats(ORDER) if f != "country"], SEED + i, tune=False).proba(a.iloc[t2])))
    return out


def transfer(L):
    J = [delayed(loco_task)(r, t, M5.target_frame(L, r, t), c, m) for r in RSPEC for t in "AB" for c in COUNTRIES for m in ("logit", "catboost")]
    T = save(pd.DataFrame([x for o in Parallel(n_jobs=N_JOBS)(J) for x in o]), "leave_country_out.csv")
    show(T[(T.target == "A") & ~T.suppressed & (T.model == "catboost")][["line", "test_country", "set", "positives", "auroc", "auroc_lo", "auroc_hi", "recall_20"]], "leave one country out, target A, CatBoost")
    J = [delayed(ctask)(r, M5.target_frame(L, r, "A"), i, tr, te) for r in RSPEC for i, (tr, te) in enumerate(M5.splits(M5.target_frame(L, r, "A")))]; O = {}
    for o in Parallel(n_jobs=N_JOBS)(J):
        for r, m, w, i, te, p in o: O.setdefault((r, m, w), np.full((3, len(M5.target_frame(L, r, "A"))), np.nan))[i // 5, te] = p
    rows = []
    for r in RSPEC:
        a = M5.target_frame(L, r, "A"); y = a.hc.to_numpy()
        for m in ("logit", "catboost"):
            for c in COUNTRIES:
                ix = np.where(a.country == c)[0]; p, q = O[(r, m, "pooled")][:, ix].mean(0), O[(r, m, "country only")][:, ix].mean(0) if (r, m, "country only") in O else None; pos = int(y[ix].sum())
                if pos < MIN_POS or np.isnan(q).any(): rows.append({"line": r, "model": m, "country": c, "n": len(ix), "positives": pos, "suppressed": True}); continue
                rng = np.random.default_rng(SEED); d = []
                for _ in range(1000):
                    i = rng.integers(0, len(ix), len(ix)); yy = y[ix][i]
                    if 0 < yy.sum() < len(yy): d.append(roc_auc_score(yy, p[i]) - roc_auc_score(yy, q[i]))
                e = roc_auc_score(y[ix], p) - roc_auc_score(y[ix], q); rows.append({"line": r, "model": m, "country": c, "n": len(ix), "positives": pos, "suppressed": False, "auroc_pooled": roc_auc_score(y[ix], p), "auroc_country_only": roc_auc_score(y[ix], q),
                             "pooled_minus_country": e, "lo": np.percentile(d, 2.5), "hi": np.percentile(d, 97.5), "p": 2 * stats.norm.sf(abs(e) / np.std(d, ddof=1))})
    T = pd.DataFrame(rows); T["p_holm"] = holm(T.p); show(save(T, "pooled_vs_country.csv"), "pooled against country-only training")


SUBS = [tuple(b for b in ORDER if b in ("I",) + c) for k in range(6) for c in itertools.combinations("HDSRC", k)]


def stask(r, m, a, i, tr, te):
    y = a.hc.to_numpy(); A = a.iloc[tr].reset_index(drop=True); ya = y[tr]; inner = {s: [] for s in SUBS}
    for u, v in StratifiedKFold(3, shuffle=True, random_state=SEED + i).split(A, ya):
        for s in SUBS: inner[s].append(roc_auc_score(ya[v], Model(m, *FIXED[m], SEED).fit(A.iloc[u], ya[u], feats(s)).score(A.iloc[v])))
    best = max(inner, key=lambda s: np.mean(inner[s])); f = lambda s: roc_auc_score(y[te], Model(m, *FIXED[m], SEED).fit(A, ya, feats(s)).score(a.iloc[te]))
    return {"line": r, "model": m, "i": i, "chosen": "+".join(best), "auroc_chosen": f(best), "auroc_full": f(tuple(ORDER)), "auroc_income": f(("I",))}


def stability(L):
    J = [delayed(stask)(r, m, M5.target_frame(L, r, "A"), i, tr, te) for r in RSPEC for m in ("logit", "catboost") for i, (tr, te) in enumerate(M5.splits(M5.target_frame(L, r, "A")))]
    S = pd.DataFrame(Parallel(n_jobs=N_JOBS)(J)); save(S, "selection_folds.csv"); rows = []
    for (r, m), g in S.groupby(["line", "model"]):
        sets = g.chosen.str.split("+"); top = g.chosen.value_counts(); d = nb_ttest(g.auroc_chosen - g.auroc_full, .25)
        rows.append({"line": r, "model": m, "outer_folds": len(g), **{f"freq_{BLOCK_NAME[b]}": np.mean([b in s for s in sets]) for b in "HDSRC"}, "distinct_sets": len(top), "most_frequent_set": top.index[0], "its_frequency": top.iloc[0] / len(g),
                     "auroc_chosen": g.auroc_chosen.mean(), "auroc_full": g.auroc_full.mean(), "auroc_income": g.auroc_income.mean(), "chosen_minus_full": d["diff"], "lo": d["lo"], "hi": d["hi"], "p": d["p"]})
    show(save(pd.DataFrame(rows), "selection_stability.csv"), "which blocks the nested search keeps")


def training_sample(L):
    src = [p for p in (ROOT / "scripts/v12").glob("*.py") if "load_pool_frame" in p.read_text()]
    rows = [{"check": "v12 scripts that load the six non-study countries", "result": len(src)}, {"check": "v12 common.labels() keeps only the five study countries", "result": "country.isin(COUNTRIES)" in (ROOT / "scripts/v12/common.py").read_text()},
            {"check": "countries in the v13 analysis sample", "result": ", ".join(sorted(L["R0"].country.unique()))}, {"check": "households in the v13 analysis sample", "result": len(L["R0"])},
            {"check": "where the extra countries ARE used", "result": "only the earlier pipeline (scripts/build_pooled_extra.py, build_loco_validation.py, build_climate_multilevel.py 'pool' rows)"}]
    show(save(pd.DataFrame(rows), "training_sample_check.csv"), "training sample")


if __name__ == "__main__":
    L = pickle.load(open(CACHE / "labels.pkl", "rb")); training_sample(L); transfer(L); stability(L); grouped(L)
