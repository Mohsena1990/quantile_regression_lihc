"""The strategies of config/strategies.json at baseline (no price scenario), next to income only and the scheme rule: same low-income
development households, thresholds and budgets as 08_benchmarks.py. Points and tie-breaks are fixed in the file, so nothing is fitted.
policy_rules.csv        reached, lottery, lift (95% bootstrap CI within country), highest possible lift; all five and per country
policy_rules_tests.csv  each strategy minus income only, scheme rule and lottery: paired bootstrap, Holm within threshold x budget
policy_rules_ranks.csv  how much each strategy separates low-income households: share in the largest tied group per country"""
from common import *
from models import *
import pickle
from importlib import import_module
from strategies import load, rule_score
M5, B8 = import_module("05_main_prediction"), import_module("08_benchmarks")

if __name__ == "__main__":
    rules = load(); L = pickle.load(open(CACHE / "labels.pkl", "rb")); rows, tests, ranks = [], [], []
    if not rules: raise SystemExit(0)
    for r in B8.LINES:
        a = M5.target_frame(L, r, "A"); y = a.hc.to_numpy().astype(float); bi = B8.country_boot(a, SEED)
        S = {"random": np.zeros(len(a)), "income": -a.income_bracket.to_numpy(), "scheme rule": (100 * (a.pensioner_hh + a.children_hh + a.single_parent) - a.income_bracket).to_numpy(), **{k: rule_score(a, v) for k, v in rules.items()}}
        if r == "R0": ranks += [{"strategy": k, "country": c, "n_low_income": int((a.country == c).sum()), "distinct_ranks": len(q := pd.Series(s[a.country == c]).value_counts(normalize=True)), "largest_tied_group": q.max()} for k, s in S.items() for c in COUNTRIES]
        for b in BUDGETS:
            sel = {k: select_by_country(s, a.country, b) for k, s in S.items()}; bs = {k: np.array([(s[i] * y[i]).sum() / y[i].sum() for i in bi]) for k, s in sel.items()}
            for k, s in sel.items():
                for c in [ALL] + COUNTRIES:
                    m = np.ones(len(a), bool) if c == ALL else (a.country == c).to_numpy(); row = {"line": r, "budget": b, "strategy": k, "country": c, "n_low_income": int(m.sum()), "energy_poor": int(y[m].sum()), "suppressed": y[m].sum() < MIN_POS}
                    if not row["suppressed"]:
                        u = budget_metrics(y[m], s[m]); d = bs[k] if c == ALL else np.array([(s[i] * y[i])[m[i]].sum() / max(y[i][m[i]].sum(), 1) for i in bi]); lo, hi = np.percentile(d, [2.5, 97.5])
                        row.update(reached=u["recall"], reached_lo=lo, reached_hi=hi, precision=u["precision"], lottery=b, lift=u["recall"] / b, lift_lo=lo / b, lift_hi=hi / b, lift_max=min(1 / b, m.sum() / y[m].sum()))
                    rows.append(row)
            for k in rules:
                for o in ("random", "income", "scheme rule"): e = ((sel[k] - sel[o]) * y).sum() / y.sum(); d = bs[k] - bs[o]; tests.append({"line": r, "budget": b, "strategy": k, "minus": o, "reached_diff": e, "lo": np.percentile(d, 2.5), "hi": np.percentile(d, 97.5), "p": 2 * stats.norm.sf(abs(e) / d.std(ddof=1))})
    T = pd.DataFrame(tests); T["p_holm"] = T.groupby(["line", "budget"]).p.transform(lambda p: holm(p)); R = save(pd.DataFrame(rows), "policy_rules.csv"); save(T, "policy_rules_tests.csv"); show(save(pd.DataFrame(ranks), "policy_rules_ranks.csv"), "how finely each strategy ranks", 2)
    x = R[(R.budget == .2) & ~R.suppressed.astype(bool)]; show(x[["line", "country", "strategy", "energy_poor", "reached", "lottery", "lift", "lift_lo", "lift_hi", "lift_max"]], "lift at 20%", 2); show(T[T.budget == .2], "differences at 20%")
