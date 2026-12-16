"""Checks added for the manuscript (v24), on the low-income development households (target A), 20% budget unless stated.
extra_rule_sensitivity.csv   country strategies with every income limit moved one decile down / up, and without the floor-area cap
extra_consensus.csv          consensus target: high cost under at least 3 of the 4 matched thresholds R0-R3; share, overlap, and how
                             each strategy reaches it (lift over a lottery, 95% country-stratified bootstrap CI)
extra_per_1000.csv           benchmarks.csv expressed per 1,000 supported low-income households (energy-poor households reached, and
                             households helped that are not energy poor)
Logit strategies are refitted with 5-fold cross-validation exactly as in 10_rdm.py; CatBoost is not refitted here."""
import copy, json, pickle
from importlib import import_module
from common import *
from models import *
from strategies import load, rule_score
B8 = import_module("08_benchmarks")
LINES4 = ["R0", "R1", "R2", "R3"]
BUDGET = 0.20


def labels():
    f = CACHE / "labels.pkl"
    if f.exists(): return pickle.load(open(f, "rb"))
    L = all_labels(load_dev()); pickle.dump(L, open(f, "wb")); return L


def shift(spec, k=0, drop_h3=False):
    s = copy.deepcopy(spec); out = []
    for c in s["conditions"]:
        tests = c.get("all", [c])
        if drop_h3: tests = [t for t in tests if t["variable"] != "H3"]
        for t in tests:
            if t["variable"] == "income_bracket": t["value"] = int(min(10, max(1, t["value"] + k)))
        if "all" in c:
            if len(tests) >= 2: c["all"] = tests
            else: c = {**{q: v for q, v in c.items() if q != "all"}, **tests[0]}
        out.append(c)
    s["conditions"] = out; return s


def lift_ci(y, sel, bi, b):
    r = (sel * y).sum() / y.sum(); d = np.array([(sel[i] * y[i]).sum() / y[i].sum() for i in bi])
    return r / b, np.percentile(d, 2.5) / b, np.percentile(d, 97.5) / b


def logit_scores(a, y):
    a = a.assign(fuel_c=a.primary_heating_fuel.map(B8.FUEL).fillna("other") + "_" + a.country, bracket_c=a.income_bracket.astype(int).astype(str))
    S = {}
    for nm, fs, C in (("income + fuel (logit)", ["country", "bracket_c", "fuel_c"], .3), ("all blocks (logit)", feats(ORDER), .05)):
        z = np.zeros(len(a))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED).split(a, y): z[te] = Model("logit", dict(C=C), 0, SEED).fit(a.iloc[tr], y[tr], fs).score(a.iloc[te])
        S[nm] = z
    return S


def main():
    L = labels(); rules = load(); rows = []
    # 1. sensitivity of the coded rules
    for r in LINES4:
        a = M5.target_frame(L, r, "A"); y = a.hc.to_numpy().astype(float); bi = B8.country_boot(a, SEED)
        for name, spec in rules.items():
            for var, sp in (("as coded", spec), ("income limits -1 decile", shift(spec, -1)), ("income limits +1 decile", shift(spec, +1)),
                            ("no floor-area cap", shift(spec, 0, True))):
                l, lo, hi = lift_ci(y, select_by_country(rule_score(a, sp), a.country, BUDGET), bi, BUDGET)
                rows.append({"line": r, "strategy": name, "variant": var, "lift": l, "lo": lo, "hi": hi})
    save(pd.DataFrame(rows), "extra_rule_sensitivity.csv")
    # 2. consensus target
    key = ["UID"]; F = {r: M5.target_frame(L, r, "A")[key + ["hc"]].rename(columns={"hc": r}) for r in LINES4}
    base = M5.target_frame(L, "R0", "A"); m = base.copy()
    for r in LINES4: m = m.drop(columns=[r], errors="ignore").merge(F[r], on=key, how="inner")
    m["n_lines"] = m[LINES4].sum(axis=1); m["consensus"] = (m.n_lines >= 3).astype(int)
    over = [{"statistic": f"high cost under exactly {k} of 4 thresholds", "share": float((m.n_lines == k).mean())} for k in range(5)]
    over += [{"statistic": f"pairwise agreement {p}-{q}", "share": float((m[p] == m[q]).mean())} for i, p in enumerate(LINES4) for q in LINES4[i + 1:]]
    over += [{"statistic": f"Jaccard high cost {p}-{q}", "share": float(((m[p] == 1) & (m[q] == 1)).sum() / max(((m[p] == 1) | (m[q] == 1)).sum(), 1))} for i, p in enumerate(LINES4) for q in LINES4[i + 1:]]
    over.append({"statistic": "n low-income households in all four frames", "share": float(len(m))})
    y = m.consensus.to_numpy().astype(float); bi = B8.country_boot(m, SEED)
    S = {"random": np.zeros(len(m)), "income only": -m.income_bracket.to_numpy(), "scheme rule (income + type)": (100 * (m.pensioner_hh + m.children_hh + m.single_parent) - m.income_bracket).to_numpy(),
         **{k: rule_score(m, v) for k, v in rules.items()}, **logit_scores(m, y)}
    res = []
    for b in BUDGETS:
        for k, z in S.items():
            sel = select_by_country(z, m.country, b); l, lo, hi = lift_ci(y, sel, bi, b)
            res.append({"budget": b, "strategy": k, "consensus_share": y.mean(), "reached": l * b, "lift": l, "lo": lo, "hi": hi, "lift_max": min(1 / b, 1 / y.mean())})
    pd.DataFrame(over).to_csv(OUT / "extra_consensus_overlap.csv", index=False); save(pd.DataFrame(res), "extra_consensus.csv")
    # 3. per 1,000 supported households (from benchmarks.csv, all five)
    bm = pd.read_csv(OUT / "benchmarks.csv"); bm = bm[(bm.country == ALL)]
    bm = bm.assign(reached_per_1000=1000 * bm.precision, not_energy_poor_per_1000=1000 * (1 - bm.precision))
    save(bm[["line", "budget", "strategy", "energy_poor", "n_low_income", "recall", "precision", "reached_per_1000", "not_energy_poor_per_1000"]], "extra_per_1000.csv")


M5 = import_module("05_main_prediction")
if __name__ == "__main__":
    main()
