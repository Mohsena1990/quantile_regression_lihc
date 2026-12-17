"""Energy-specific validity: which hardship items ENABLE.EU has, and whether high cost is linked to them (low-income households).
Model and bootstrap are those of 04_validity.py (Eq. 4: logit on high cost with income-bracket and country effects, HC1; adjusted gap from
the linear probability model; 1,000 paired bootstraps with all thresholds recomputed; same seeds). Only development households.
validity_energy_items.csv    every candidate concept / item, wording, countries, n non-missing and events among low-income households
validity_energy.csv          item x threshold x scope, unweighted and weighted;  validity_energy_paired.csv  threshold differences
p_holm: across thresholds (or comparisons) within one item and scope, as in validity.csv. p_holm_all_items: also across the items.
Verdict "too few cases": fewer than 30 high-cost households under a threshold, or fewer than 5 events (all of Spain alone).
validity_energy_size_check.csv  C4E also mentions a too large dwelling: the same logit with floor-area group and household size added
                             (added after seeing the main result)
Equivalence: TOST with a margin of 5 points on the adjusted gap, Holm-corrected in the same family. No existing file is written."""
from common import *
from importlib import import_module
from joblib import Parallel, delayed
V = import_module("04_validity"); HU_ES = "HU + ES"; B, MARGIN = 1000, .05
ITEMS = {                                                                      # item: (concept, coded as 1, kind)
    "cold_home": ("C1A", "indoor temperature in winter", "19 C or below (codes 4-5)", "direct"),
    "bill_problem": ("C5B", "paying the heating bill", "'paying the bill is not a problem for me': not at all / not really (codes 1-2)", "direct"),
    "partial_heating": ("C3", "cutting back on heating", "heats only the rooms in use (code 2); can also be thrift, not hardship", "proxy"),
    "high_heating_cost": ("C4E", "high heating costs", "'dwelling too large, with high heating costs, but I don't want / can't afford to move': somewhat / very much (codes 4-5)", "proxy"),
    "burns_garbage": ("C5D", "coping with bills", "'I use my garbage for heating so I've managed to reduce my bill': somewhat / very much (codes 4-5)", "proxy")}
NONE = {"inability to keep the home adequately warm": "no such question", "arrears on utility bills": "no such question", "damp, mould or leaks": "no such question", "cutting back on other needs to pay energy bills": "no such question", "disconnection for non-payment": "no such question"}
OTHER = {"S7": ("aid", "public aid for energy bills", "asked in all five countries, but a policy outcome, not hardship; already in validity.csv"), "S8": ("hardship", "income hardship", "asked in all five countries, but general income, not energy; already in validity.csv")}


def five(s): s = pd.to_numeric(s, errors="coerce"); return s.where(s.between(1, 5))


def prepare():
    from data.enable import HOUSEHOLD_SHEET
    d = load_dev(); x = pd.read_excel(RAW, sheet_name=HOUSEHOLD_SHEET, usecols=["UID", "C5D"]); d = d.drop(columns=[c for c in ["C5D"] if c in d]).merge(x[x.UID.isin(d.UID)], on="UID", how="left", validate="one_to_one")
    for k, c in (("high_heating_cost", "C4E"), ("burns_garbage", "C5D")): d[k] = (five(d[c]) >= 4).astype(float).where(five(d[c]).notna())
    return d


def boot(e, folds, seeds):
    V.CRIT = {k: "" for k in ITEMS}; return [V._boot(e, folds, s) for s in seeds]   # set inside the worker: 04_validity keeps its own list


def tost(g, s): return np.maximum(stats.norm.sf((g + MARGIN) / s), stats.norm.cdf((g - MARGIN) / s))


def families(T, item, p="p", q="p_tost_5pp", extra=()):
    for new, old, by in (("p_holm", p, ["criterion"]), ("p_holm_all_items", p, []), ("p_tost_holm", q, ["criterion"])):
        T[new] = T.groupby([*by, "country", *extra])[old].transform(lambda s: holm(s))
    T["verdict"] = np.select([(T.p_holm < .05) & (T.p_tost_holm < .05), T.p_holm < .05, T.p_tost_holm < .05], ["difference, but smaller than 5 points", "difference", "no difference (within 5 points)"], "cannot tell apart"); return T


if __name__ == "__main__":
    dev = prepare(); L = all_labels(dev); lo = V.add(eligible(dev, "burden")); lo = lo[lo.income_bracket <= 3]; n = lo.country.value_counts(); rows = []
    for k, (c, concept, code, kind) in ITEMS.items():
        g = lo.groupby("country")[k]; rows += [{"concept": concept, "item": c, "criterion": k, "kind": kind, "coded_1_if": code, "country": x, "asked": bool(g.count()[x]), "n_low_income": int(n[x]), "n_non_missing": int(g.count()[x]), "events": int(g.sum()[x]), "share": g.mean()[x]} for x in COUNTRIES]
    for c, (k, concept, why) in OTHER.items():
        g = lo.groupby("country")[k]; rows += [{"concept": concept, "item": c, "criterion": k, "kind": "not used here", "coded_1_if": why, "country": x, "asked": True, "n_low_income": int(n[x]), "n_non_missing": int(g.count()[x]), "events": int(g.sum()[x]), "share": g.mean()[x]} for x in COUNTRIES]
    rows += [{"concept": c, "kind": "absent", "coded_1_if": w, "country": ALL, "asked": False} for c, w in NONE.items()]
    I = save(pd.DataFrame(rows), "validity_energy_items.csv"); show(I[I.asked.astype(bool)].drop(columns=["coded_1_if", "asked"]), "items")

    got = {}; V.CRIT = {k: "" for k in ITEMS}; V.split_save = lambda T, name, col="criterion": got.setdefault(name, T); V.scope = lambda k, c: HU_ES if c == ALL else c; V.show = lambda *a, **k: None
    V.regress(L); T = got["validity.csv"]; T = T[T.n > 0].copy(); assert set(T.country) <= {HU_ES, "Hungary", "Spain"}
    T = T.rename(columns={"p_tost_5pp": "p_tost_raw_5pp", "p_tost_adj_5pp": "p_tost_5pp"}).drop(columns=["p_holm", "equivalent_within_5pp"]); T["detectable_gap_80pct_power"] = 2.802 * T.gap_adj_se
    T = families(T, "threshold", p="p", extra=("weighted",)); nh = {(k, c, r): L[r][(L[r].li == 1) & L[r][k].notna() & (L[r].country.isin(["Hungary", "Spain"]) if c == HU_ES else L[r].country == c)].hc.sum() for k in ITEMS for c in (HU_ES, "Hungary", "Spain") for r in V.LINES}; ev = T.groupby(["criterion", "country"]).events.max()
    T["n_high_cost"] = [nh[(k, c, r)] for k, c, r in zip(T.criterion, T.country, T.threshold)]; T.loc[(T.n_high_cost < MIN_POS) | (T.events < 5), "verdict"] = "too few cases"; assert T[T.gap_adj.isna()].verdict.eq("too few cases").all(); save(T, "validity_energy.csv")
    rows = []
    for r in V.LINES:
        g = L[r]; g = g[(g.li == 1) & g.high_heating_cost.notna()].assign(inc=lambda t: t.income_bracket.astype(int).astype(str), floor=lambda t: t.H3.fillna(0).astype(int).astype(str), size=lambda t: t.household_size.clip(upper=5))
        for nm, x in (("Eq. 4", ""), ("Eq. 4 + floor area + household size", " + C(floor) + size")): z = g.dropna(subset=["size"]); m = V.smf.glm(f"high_heating_cost ~ hc + C(inc) + C(country){x}", z, family=V.sm.families.Binomial()).fit(cov_type="HC1"); q = np.exp(m.conf_int().loc["hc"]); rows.append({"criterion": "high_heating_cost", "country": HU_ES, "threshold": r, "model": nm, "n": len(z), "or": np.exp(m.params["hc"]), "or_lo": q[0], "or_hi": q[1], "p": m.pvalues["hc"]})
    Z = pd.DataFrame(rows); Z["p_holm"] = Z.groupby("model").p.transform(lambda q: holm(q)); show(save(Z, "validity_energy_size_check.csv"), "C4E with dwelling and household size")

    e = V.add(eligible(dev, "burden"))[["country", "cost", "income_bracket", "income_eur_total", *dict.fromkeys(V.NEED_CLIM), *ITEMS]]; folds = {}
    for c, g in e.groupby("country"):
        f = np.zeros(len(g), int)
        for j, (_, te) in enumerate(V.KFold(5, shuffle=True, random_state=7).split(g)): f[te] = j
        folds[c] = f
    pt = V._boot_point(e, folds); ch = np.array_split(np.arange(SEED, SEED + B), 4 * N_JOBS)
    bs = pd.DataFrame([x for o in Parallel(n_jobs=N_JOBS)(delayed(boot)(e, folds, [int(i) for i in s]) for s in ch) for x in o]); rows = []
    for k in ITEMS:
        for c in (ALL, "Hungary", "Spain"):
            for a, b in (("R1", "R0"), ("R2", "R0"), ("R3", "R0"), ("R2", "R1"), ("R3", "R1"), ("R3", "R2"), ("R2_50", "R0"), ("R3_50", "R0")):
                d = (bs[(k, c, a)] - bs[(k, c, b)]).dropna()
                if len(d) < .9 * B: continue
                g, s = pt[(k, c, a)] - pt[(k, c, b)], d.std(ddof=1); rows.append({"criterion": k, "country": V.scope(k, c), "comparison": f"{a} - {b}", "gap_a": pt[(k, c, a)], "gap_b": pt[(k, c, b)], "difference": g, "se": s, "lo": d.quantile(.025), "hi": d.quantile(.975), "p": 2 * stats.norm.sf(abs(g / s)), "p_tost_5pp": tost(g, s), "detectable_difference_80pct_power": 2.802 * s, "B": len(d)})
    Q = families(pd.DataFrame(rows), "comparison"); Q["min_n_high_cost"] = [min(nh[(k, c, x)] for x in w.split(" - ")) for k, c, w in zip(Q.criterion, Q.country, Q.comparison)]; Q.loc[(Q.min_n_high_cost < MIN_POS) | [ev[(k, c)] < 5 for k, c in zip(Q.criterion, Q.country)], "verdict"] = "too few cases"; save(Q, "validity_energy_paired.csv")

    # the two items already analysed must come out as in the existing tables
    old = pd.concat([pd.read_csv(OUT / "validity.csv"), pd.read_csv(OUT / "supplementary/validity_cold_home.csv")]); key = ["criterion", "country", "threshold", "weighted"]; m = T.merge(old, on=key, suffixes=("", "_old")); print("rows also in validity.csv / supplement:", len(m), "max |difference| in OR and adjusted gap:", (m["or"] - m["or_old"]).abs().max(), (m.gap_adj - m.gap_adj_old).abs().max())
    old = pd.concat([pd.read_csv(OUT / "validity_paired.csv"), pd.read_csv(OUT / "supplementary/validity_paired_cold_home.csv")]); m = Q.merge(old, on=["criterion", "country", "comparison"], suffixes=("", "_old")); print("paired rows also in existing tables:", len(m), "max |difference| in estimate and SE:", (m.difference - m.difference_old).abs().max(), (m.se - m.se_old).abs().max())
    x = T[(T.country == HU_ES) & ~T.weighted.astype(bool)]; show(x[["criterion", "threshold", "n", "n_high_cost", "events", "or", "or_lo", "or_hi", "p", "p_holm", "p_holm_all_items", "gap_adj", "gap_adj_lo", "gap_adj_hi", "p_tost_holm", "detectable_gap_80pct_power", "verdict"]], "validity, Hungary + Spain")
    show(Q[Q.country == HU_ES][["criterion", "comparison", "difference", "lo", "hi", "p", "p_holm", "p_tost_5pp", "p_tost_holm", "detectable_difference_80pct_power", "verdict"]], "paired, Hungary + Spain"); print(T.groupby(["country", "weighted", "verdict"]).size(), Q.groupby(["country", "verdict"]).size())
