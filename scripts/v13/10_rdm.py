"""Task 10: robust decision making (XLRM) with the EMA Workbench. Price scenarios are STYLISED AND EXPLORATORY, not forecasts.

X  threshold family {R0, R1, R2, R3}; tau in [0.50, 0.90]; income definition {a, b, c}; price multipliers 0.8-2.0 for gas, electricity,
   solid fuels and district heating; carbon price 0-150 EUR/tCO2 on gas, coal and oil burned at home; budget 10-30% of low-income households
L  targeting strategies of task 8, + country rules from config/strategies.json when the qualitative strand supplies it (absent: skipped)
R  every scenario re-prices each household's bills, recomputes the threshold and relabels. Logit strategies are RETRAINED in each scenario
   (5-fold, out of fold); the CatBoost model and the depth-3 tree are trained once on the baseline (R2, tau 0.80, 20% high cost, all
   households, out of fold) and used as FIXED SCREENERS
M  share of energy-poor households reached (recall), leakage, regret = best strategy's recall in the scenario - own recall

Re-pricing: bill' = electricity x m_el + heating x sum_f share_f x m_f + P_CO2 x sum_f kWh_f x EF_f; shares = H6A heating-source shares (of heating,
taken as shares of the heating bill); kWh_f = share_f x modelled heating need (lib/identification/required_heat.py). No behavioural
response. No carbon cost on electricity or district heat (covered upstream; their price multipliers span it). Oil and other: multiplier 1.
Emission factors: IPCC 2006 Guidelines, vol. 2, table 2.2 (natural gas 56.1, other bituminous coal 94.6, gas/diesel oil 74.1 kg CO2/GJ)."""
from common import *
from models import *
import json, pickle
from importlib import import_module
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold
from lib.identification.lines import expenditure_threshold
from lib.identification.required_heat import required_heat_kwh
M5, B8 = import_module("05_main_prediction"), import_module("08_benchmarks")
N = int(os.environ.get("V13_SCENARIOS", "2000"))
EF = {"H6A3": 56.1 * 3.6 / 1e6, "H6A5": 94.6 * 3.6 / 1e6, "H6A7": 74.1 * 3.6 / 1e6}                # t CO2 per kWh: gas, coal, oil
SHARE = [f"H6A{i}" for i in range(1, 12)]
PRICE = {"H6A1": "m_electricity", "H6A10": "m_electricity", "H6A2": "m_district", "H6A3": "m_gas", **{f"H6A{i}": "m_solid" for i in (4, 5, 6, 8, 9)}}
STRAT = ["random", "income only", "scheme rule (income + type)", "income + type (logit, retrained)", "income + fuel (logit, retrained)", "all blocks (logit, retrained)", "tree, depth 3 (fixed)", "full model CatBoost (fixed)"]
FAIL = 0.10                                                                                           # regret above 10 points = failure


def base_frame(dev):
    e = eligible(dev, "burden").reset_index(drop=True); s = e[SHARE].apply(pd.to_numeric, errors="coerce").replace(99, np.nan).fillna(0.0); t = s.sum(axis=1)
    e[SHARE] = s.div(t.where(t > 0), axis=0).fillna(0.0); e["known_mix"] = t > 0; k = required_heat_kwh(e); e["need_kwh"] = k.fillna(k.groupby([e.country, e.H3.fillna(0)]).transform("median")).fillna(k.groupby(e.country).transform("median"))
    e["base_cost"] = e.cost; assert np.allclose(e.heating_cost_eur + e.electricity_cost_eur, e.cost); return e


def reprice(e, x):
    m = sum(e[f] * x.get(PRICE.get(f, ""), 1.0) for f in SHARE).where(e.known_mix, 1.0); co2 = sum(e[f] * e.need_kwh * ef for f, ef in EF.items())
    return e.electricity_cost_eur * x["m_electricity"] + e.heating_cost_eur * m + x["carbon_price"] * co2 * (e.heating_cost_eur > 0)


def screeners(e):
    """Baseline labels (R2 at matched 20%), all households; out-of-fold scores of the two fixed screeners."""
    t, _ = matched(e, expenditure_threshold(e, RSPEC["R2"], TAU_MATCH)); y = (e.cost > t).astype(int).to_numpy(); X = B8.simple_x(e); out = {"full": np.zeros(len(e)), "tree": np.zeros(len(e))}
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED).split(e, e.country + y.astype(str)):
        out["full"][te] = Model("catboost", *FIXED["catboost"], SEED).fit(e.iloc[tr], y[tr], feats(ORDER)).score(e.iloc[te]); out["tree"][te] = B8.tree().fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]
    return out


def strategies_file():
    f = ROOT / "config/strategies.json"
    if not f.exists():
        print("config/strategies.json not supplied yet: country-specific policy rules are NOT in the results"); return {}
    return json.loads(f.read_text())["strategies"]


OPS = {"<=": lambda a, b: a <= b, ">=": lambda a, b: a >= b, "==": lambda a, b: a == b, "in": lambda a, b: a.isin(b)}


def rule_score(g, spec):
    """A coded policy rule: points of every condition met, summed; `countries` limits it (other countries fall back to income only)."""
    s = pd.Series(0.0, g.index)
    for c in spec["conditions"]: s += c.get("points", 1) * OPS[c["op"]](g[c["variable"]], c["value"]).astype(float)
    own = g.country.isin(spec.get("countries", COUNTRIES)); return (s * 100 - g.income_bracket).where(own, -g.income_bracket).to_numpy()


def scenario(e, LI, scr, rules, x, i):
    d = e.copy(); d["cost"] = reprice(e, x); fam = RSPEC[x["threshold"]]
    d["hc"] = (d.cost > expenditure_threshold(d, fam, x["tau"])).astype(int); d["li"] = LI[x["income"]].to_numpy(); ix = np.where(d.li == 1)[0]; a = d.iloc[ix].reset_index(drop=True); y = a.hc.to_numpy()
    S = {"random": np.zeros(len(a)), "income only": -a.income_bracket.to_numpy(), "scheme rule (income + type)": (100 * (a.pensioner_hh + a.children_hh + a.single_parent) - a.income_bracket).to_numpy(), "tree, depth 3 (fixed)": scr["tree"][ix], "full model CatBoost (fixed)": scr["full"][ix]}
    a = a.assign(fuel_c=a.primary_heating_fuel.map(B8.FUEL).fillna("other") + "_" + a.country, bracket_c=a.income_bracket.astype(int).astype(str))
    for nm, fs, C in (("income + type (logit, retrained)", ["country", "bracket_c", "pensioner_hh", "children_hh", "single_parent"], .3), ("income + fuel (logit, retrained)", ["country", "bracket_c", "fuel_c"], .3), ("all blocks (logit, retrained)", feats(ORDER), .05)):
        z = np.zeros(len(a))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED).split(a, y): z[te] = Model("logit", dict(C=C), 0, SEED).fit(a.iloc[tr], y[tr], fs).score(a.iloc[te])
        S[nm] = z
    for k, v in rules.items(): S[k] = rule_score(a, v)
    rec = {}; lk = {}
    for k, z in S.items():
        m = budget_metrics(y, select_by_country(z, a.country, x["budget"])); rec[k], lk[k] = m["recall"], 1 - m["precision"]
    top = max(rec.values()); n = {"scenario": i, **x, "n_low_income": len(a), "energy_poor": int(y.sum()), "energy_poor_share": y.sum() / len(e), "median_bill_change": (d.cost / e.base_cost).median() - 1}
    return [{**n, "strategy": k, "reached": rec[k], "leakage": lk[k], "regret": top - rec[k]} for k in S]


def sample(n):
    from ema_workbench import CategoricalParameter, Model as EMAModel, RealParameter, ScalarOutcome
    from ema_workbench.em_framework import samplers
    m = EMAModel("lihc", function=lambda **kw: {"reached": 0.0})
    m.uncertainties = [CategoricalParameter("threshold", list(RSPEC)), RealParameter("tau", 0.50, 0.90), CategoricalParameter("income", list(INCOME_DEFS)), *[RealParameter(v, 0.8, 2.0) for v in ("m_gas", "m_electricity", "m_solid", "m_district")], RealParameter("carbon_price", 0, 150), RealParameter("budget", 0.10, 0.30)]
    m.outcomes = [ScalarOutcome("reached")]; np.random.seed(SEED); np.random.default_rng(SEED)
    try: des = samplers.sample_uncertainties(m, n, sampler=samplers.LHSSampler())
    except TypeError: des = samplers.LHSSampler().generate_designs(m.uncertainties, n)
    out = []
    for q in des:
        q = dict(q) if not hasattr(q, "data") else dict(q.data); out.append({k: (getattr(v, "value", v) if k in ("threshold", "income") else float(v)) for k, v in q.items() if k in {u.name for u in m.uncertainties}})
    return out


def prim_boxes(D):
    from ema_workbench.analysis import prim
    X0 = ["threshold", "tau", "income", "m_gas", "m_electricity", "m_solid", "m_district", "carbon_price", "budget"]; rows = []
    for s, g in D.groupby("strategy"):
        if s == "random": continue
        x, y = g[X0].reset_index(drop=True).copy(), (g.regret > FAIL).to_numpy(); crit = f"regret > {FAIL:.2f}"
        if not 0.05 <= y.mean() <= 0.75: q = g.regret.quantile(.75); y = (g.regret > q).to_numpy(); crit = f"regret > {q:.3f} (its own worst quarter)"
        for c in ("threshold", "income"): x[c] = x[c].astype("category")
        try:
            bx = prim.Prim(x, y, threshold=0.5 if y.mean() < .5 else min(.95, y.mean() + .1), peel_alpha=0.05).find_box(); t = bx.peeling_trajectory
            ok = t[(t.coverage >= .5)]; j = int(ok.density.idxmax()); b, lim = bx.box_lims[j], []
            for c in X0:
                lo = b[c].tolist()
                if c in ("threshold", "income"):
                    s_, full = set(b[c].iloc[0]), set(x[c].cat.categories)
                    if s_ != full: lim.append(f"{c} in {{{', '.join(sorted(s_))}}}")
                elif lo[0] > x[c].min() + 1e-9 or lo[1] < x[c].max() - 1e-9: lim.append(f"{c} {lo[0]:.2f}-{lo[1]:.2f}")
            rows.append({"strategy": s, "failure": crit, "failure_rate": y.mean(), "coverage": t.coverage[j], "density": t.density[j], "mass": t["mass"][j], "restricted_dimensions": len(lim), "box": "; ".join(lim) or "no restriction: fails everywhere alike"})
        except Exception as ex: rows.append({"strategy": s, "failure": crit, "failure_rate": y.mean(), "box": f"PRIM failed: {type(ex).__name__}: {ex}"[:150]})
    with pd.option_context("display.max_colwidth", 200, "display.width", 260): print(save(pd.DataFrame(rows), "rdm_prim.csv").round(2).to_string())


def report(D):
    g = D.groupby("strategy"); T = pd.DataFrame({"reached_median": g.reached.median(), "reached_p10": g.reached.quantile(.1), "leakage_median": g.leakage.median(), "regret_median": g.regret.median(), "regret_p90": g.regret.quantile(.9), "regret_max": g.regret.max(),
                      "share_scenarios_best": g.regret.apply(lambda s: (s < 1e-9).mean()), "share_failing": g.regret.apply(lambda s: (s > FAIL).mean())}).reset_index().sort_values("regret_p90"); T["scenarios"] = D.scenario.nunique(); T["nature"] = "stylised, exploratory scenarios; not forecasts"
    show(save(T, "rdm_robustness.csv").drop(columns="nature"), "robustness"); q = D.groupby(["strategy", "threshold"]).regret.agg(["median", lambda s: s.quantile(.9)]).reset_index(); q.columns = ["strategy", "threshold", "regret_median", "regret_p90"]; show(save(q, "rdm_by_threshold.csv").pivot(index="strategy", columns="threshold", values="regret_median").reset_index(), "median regret by threshold")
    prim_boxes(D); plt = style(); O = [s for s in T.strategy][::-1]; fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.4), sharey=True, gridspec_kw=dict(width_ratios=[1.25, 1]))
    ax[0].boxplot([100 * D[D.strategy == s].regret for s in O], orientation="horizontal", whis=(10, 90), showfliers=False, widths=.55, medianprops=dict(color="#2a78d6", lw=2), boxprops=dict(color="#555"), whiskerprops=dict(color="#555"), capprops=dict(color="#555"))
    ax[0].set_yticks(range(1, len(O) + 1), [s.replace(" (income + type)", "").replace("full model CatBoost", "CatBoost").replace("(logit, retrained)", "(logit)") for s in O]); ax[0].set_xlabel("regret (percentage points)"); ax[0].set_title("Regret: box 25-75%, whiskers 10-90%")
    for r, dy in zip(RSPEC, (-.24, -.08, .08, .24)): ax[1].scatter([100 * D[(D.strategy == s) & (D.threshold == r)].reached.median() for s in O], np.arange(1, len(O) + 1) + dy, color=COL[r], s=16, label=r)
    ax[1].set_xlabel("energy-poor households reached (%)"); ax[1].set_title("Median reach by threshold"); fig.legend(*ax[1].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False); fig.tight_layout(rect=(0, .07, 1, 1)); save_fig(fig, "fig_rdm"); plt.close(fig)


if __name__ == "__main__":
    e = base_frame(load_dev()); LI = {k: low_income(e, k) for k in INCOME_DEFS}; rules = strategies_file()
    gas = pd.read_csv(ROOT / "artifacts/reference/gas_prices_household_2016_17.csv").groupby("country").eur_per_kwh.mean(); g = e[(e.H6A3 >= .9) & (e.heating_cost_eur > 0)].groupby("country"); chk = pd.DataFrame({"gas_heated_households": g.size(), "median_heating_bill_eur": g.heating_cost_eur.median(), "median_modelled_need_kwh": g.need_kwh.median()}); chk["gas_price_eur_per_kwh"] = gas; chk["kwh_implied_by_bill"] = chk.median_heating_bill_eur / gas; chk["need_over_bill"] = chk.median_modelled_need_kwh / chk.kwh_implied_by_bill
    show(save(chk.reset_index(), "rdm_need_check.csv"), "modelled heating need against gas bills"); X = sample(N); print(len(X), "scenarios", X[0]); scr = screeners(e)
    if "--report-only" not in sys.argv:
        out = Parallel(n_jobs=N_JOBS)(delayed(scenario)(e, LI, scr, rules, x, i) for i, x in enumerate(X))
        D = pd.DataFrame([r for o in out for r in o]); D.to_pickle(CACHE / "rdm.pkl"); D.to_csv(OUT / "rdm_scenarios.csv", index=False)
    report(pd.read_pickle(CACHE / "rdm.pkl"))
