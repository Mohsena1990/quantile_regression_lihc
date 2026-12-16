"""Adds a lottery reference and lift to every table that reports the share of energy-poor households reached. Runs last; safe to repeat.
lottery   share reached when the same number of low-income households is drawn at random = the budget share
lift      reached / lottery (= precision / share of energy poor). 1 = no better than a lottery
lift_max  highest lift possible: reaching cannot exceed 100%, and every household helped can at most be energy poor = min(1 / budget, 1 / share energy poor)
Arithmetic on finished tables only: nothing is refitted, and final_test.csv is not scored again."""
from common import *


def add(t, reached, budget, tag="", share=None, lo=None, hi=None):
    b = t[budget] if isinstance(budget, str) else budget; t[f"lottery{tag}"] = pd.Series(b, t.index).where(t[reached].notna()); t[f"lift{tag}"] = t[reached] / b
    if lo: t[f"lift{tag}_lo"], t[f"lift{tag}_hi"] = t[lo] / b, t[hi] / b
    if share is not None: t[f"lift{tag}_max"] = np.minimum(1 / share, 1 / b).where(t[reached].notna())
    return t


if __name__ == "__main__":
    R = lambda f: pd.read_csv(OUT / f); rows = []
    t = R("benchmarks.csv"); save(add(t, "recall", "budget", share=t.energy_poor / t.n_low_income, lo="recall_lo", hi="recall_hi"), "benchmarks.csv"); x = t[(t.country == ALL) & (t.budget == .2)]
    print(x.pivot_table(index="strategy", columns="line", values="lift", sort=False).round(2).to_string())
    for f in ("main_metrics.csv", "leave_country_out.csv"):
        t = R(f)
        for b in (10, 20, 30): add(t, f"recall_{b}", b / 100, f"_{b}", t.prevalence)
        save(t, f)
    t = R("income_sensitivity.csv")
    for m in ("logit", "catboost"): add(t, f"recall20_{m}", .2, f"20_{m}", t[f"prevalence_{m}"])
    save(t, "income_sensitivity.csv")
    t = R("final_test.csv"); add(t, "recall_20", .2, "_20", t.positives / t.n_test_low_income, "recall_20_lo", "recall_20_hi"); t["cv_lift_20"] = t.cv_recall_20 / .2; save(t, "final_test.csv"); show(t[["threshold", "model", "recall_20", "lottery_20", "lift_20", "lift_20_lo", "lift_20_hi", "lift_20_max", "cv_lift_20"]], "second look: lift at 20%", 2)
    t = R("fairness.csv"); t["reached"] = 1 - t.missed_rate_fnr; save(add(t, "reached", "budget"), "fairness.csv")      # group rates: no upper bound, a group can get more than the budget share
    d = add(R("rdm_scenarios.csv"), "reached", "budget"); d["lift_max"] = np.minimum(1 / d.budget, d.n_low_income / d.energy_poor); save(d, "rdm_scenarios.csv"); g = d.groupby("strategy"); t = R("rdm_robustness.csv").set_index("strategy")
    t["lottery_median"], t["lift_median"], t["lift_p10"], t["share_scenarios_beating_lottery"] = g.lottery.median(), g.lift.median(), g.lift.quantile(.1), g.apply(lambda q: (q.reached > q.lottery).mean()); t["lift_max_median"] = g.lift_max.median(); save(t.reset_index(), "rdm_robustness.csv"); show(t.reset_index()[["strategy", "reached_median", "lottery_median", "lift_median", "lift_p10", "lift_max_median", "share_scenarios_beating_lottery"]], "scenarios"); show(save(d.groupby(["threshold", "strategy"])[["reached", "lottery", "lift", "lift_max"]].median().reset_index(), "rdm_lift_by_threshold.csv").pivot(index="strategy", columns="threshold", values="lift").reset_index(), "median lift by threshold", 2)
