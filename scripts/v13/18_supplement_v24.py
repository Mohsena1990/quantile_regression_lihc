"""Supplementary tables S1-S14 (LaTeX) for manuscript v24, written to outputs/v13/supplement_v24/tables.tex from outputs/v13 CSVs."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[2]; O = ROOT / "outputs/v13"; D = O / "supplement_v24"; D.mkdir(exist_ok=True)
COUNTRIES = ["Bulgaria", "Hungary", "Italy", "Poland", "Spain"]


def esc(x):
    if isinstance(x, float):
        return "" if np.isnan(x) else f"{x:,.3f}".rstrip("0").rstrip(".") if abs(x) < 1000 else f"{x:,.0f}"
    return str(x).replace("&", "\\&").replace("%", "\\%").replace("_", "\\_").replace("#", "\\#").replace("<=", "$\\le$").replace(">=", "$\\ge$")


def table(df, caption, label, spec=None, size="\\scriptsize", note="", long=False):
    spec = spec or "l" * len(df.columns)
    head = " & ".join(esc(c) for c in df.columns) + " \\\\"
    body = "\n".join(" & ".join(esc(v) for v in r) + " \\\\" for r in df.itertuples(index=False))
    env = "longtable" if long else "tabular"
    if long:
        return (f"{{{size}\\setlength{{\\tabcolsep}}{{3pt}}\n\\begin{{longtable}}{{{spec}}}\n\\caption{{{caption}}}\\label{{{label}}}\\\\\n\\toprule\n{head}\n\\midrule\n\\endfirsthead\n"
                f"\\toprule\n{head}\n\\midrule\n\\endhead\n{body}\n\\bottomrule\n\\end{{longtable}}\n"
                + (f"\\par{{\\footnotesize\\raggedright {note}\\par}}\n" if note else "") + "}\n\\clearpage\n")
    return (f"\\begin{{table}}[!htbp]\n\\centering\n\\caption{{{caption}}}\\label{{{label}}}\n{size}\n\\setlength{{\\tabcolsep}}{{3pt}}\n"
            f"\\begin{{adjustbox}}{{max width=\\textwidth}}\n\\begin{{{env}}}{{{spec}}}\n\\toprule\n{head}\n\\midrule\n{body}\n\\bottomrule\n\\end{{{env}}}\n\\end{{adjustbox}}\n"
            + (f"\\par\\smallskip{{\\footnotesize\\raggedright {note}\\par}}\n" if note else "") + "\\end{table}\n")


T = []
# S1 sample flow
s = pd.read_csv(O / "sample_flow.csv").rename(columns={"step": "Step", "five_countries": "Five countries"}).drop(columns="all_rows")
s["Step"] = s.Step.str.replace(r"^\S+\s", "", regex=True)
T.append(table(s, "Sample flow from the ENABLE.EU household file to the analysis sample.", "tab:s1", "L{6.2cm}rrrrrr"))
# S2 missingness + brackets
m = pd.read_csv(O / "missingness.csv"); m = m[m.analysis == "standardised difference"][["missing", "country", "variable", "share_missing", "std_diff"]]
m = m.pivot_table(index=["missing", "variable"], columns="country", values="std_diff").reset_index()
m["missing"] = m.missing.map({"miss_income": "income missing", "miss_cost": "cost missing"}).fillna(m.missing)
m.columns = ["Missing item", "Variable"] + list(m.columns[2:])
b = pd.read_csv(O / "income_brackets.csv")[["country", "n_income", "share_b1_3_unweighted", "share_b1_3_weighted", "hardship_b1_3", "hardship_b4_10"]]
b.columns = ["Country", "n", "Brackets 1-3 (unweighted)", "Brackets 1-3 (weighted)", "Hardship, brackets 1-3", "Hardship, brackets 4-10"]
T.append(table(m.round(3), "Households with and without an income bracket or energy cost: standardised differences (missing minus observed) by country.", "tab:s2", note="Values above 0.2 in absolute size indicate a notable difference."))
T.append(table(b.round(3), "Income brackets: share of respondents in brackets 1--3 and share finding it difficult to live on present income.", "tab:s2b",
               note="If brackets were national tenths, 30\\% of each sample would fall in brackets 1--3."))
# S3 need-line coefficients (tau 0.8 matched, R2 and R3)
q = pd.read_csv(O / "qr_coefficients.csv"); q = q[q.tau == 0.8]
q["est"] = q.apply(lambda r: f"{r.coef_eur:,.0f} ({r.se_boot:,.0f})", axis=1)
qq = q.pivot_table(index=["line", "term"], columns="country", values="est", aggfunc="first").reset_index()
meta = q.groupby(["line", "country"]).agg(n=("n", "first"), k=("k", "first"), r1=("pseudo_R1", "first")).reset_index()
foot = "; ".join(f"{r.line} {r.country}: n = {r.n}, k = {r.k}, pseudo-$R^1$ = {r.r1:.3f}" for r in meta.itertuples())
qq.columns = ["Line", "Term"] + list(qq.columns[2:])
T.append(table(qq, "Need-line quantile regressions ($\\tau = 0.80$): coefficients in EUR per year (bootstrap SE, 500 replicates).", "tab:s3", note=foot, size="\\tiny"))
# S4 validity
v = pd.read_csv(O / "validity.csv"); v = v[(v.criterion == "hardship") & (v.country == "All five") & (v.weighted == False)]
v = v[["threshold", "n", "n_high_cost", "or", "or_lo", "or_hi", "wald_chi2", "p", "gap_adj", "gap_adj_lo", "gap_adj_hi", "cohen_h", "p_holm"]]
v.columns = ["Threshold", "n", "High cost", "OR", "OR lo", "OR hi", "Wald chi2(1)", "p", "Adj. gap", "Gap lo", "Gap hi", "Cohen h", "p (Holm)"]
pw = pd.read_csv(O / "validity_paired.csv"); pw = pw[(pw.criterion == "hardship") & (pw.country == "All five")][["comparison", "difference", "lo", "hi", "p", "p_tost_5pp", "p_holm"]]
pw.columns = ["Comparison", "Difference", "lo", "hi", "p", "p (TOST, 5 pts)", "p (Holm)"]
T.append(table(v.round(3), "Validity: logistic regression of hardship on high cost among low-income households, with country and income-bracket fixed effects (Eq.~4).", "tab:s4"))
T.append(table(pw.round(3), "Validity: paired bootstrap differences in the adjusted hardship gap between thresholds (1,000 replicates).", "tab:s4b"))
# S5 model performance by threshold, target and model
mm = pd.read_csv(O / "main_metrics.csv"); mm = mm[(mm.country == "All five") & (mm.set == "ALL")]
mm = mm[["target", "line", "model", "n", "positives", "auroc", "auroc_lo", "auroc_hi", "pr_auc", "ba", "brier", "train_auroc", "lift_20"]].sort_values(["target", "line", "model"])
mm["target"] = mm.target.map({"A": "low income", "B": "all"})
mm.columns = ["Households", "Threshold", "Model", "n", "High cost", "AUROC", "lo", "hi", "PR-AUC", "Bal. acc.", "Brier", "Train AUROC", "Lift 20%"]
T.append(table(mm.round(3), "Performance of the full model by target, threshold and model (cross-validated; Brier score after Platt scaling).", "tab:s5", size="\\tiny", long=True))
bt = pd.read_csv(O / "block_tests.csv"); bt = bt[(bt.target == "A") & (bt.metric == "auroc") & bt.family.isin(["added to income", "leave one block out"]) & bt.model.isin(["logit", "catboost"])]
bt = bt[["family", "line", "model", "block", "diff", "lo", "hi", "t", "df", "p_holm", "verdict"]]
bt.columns = ["Test", "Threshold", "Model", "Block", "AUROC diff.", "lo", "hi", "t", "df", "p (Holm)", "Verdict"]
T.append(table(bt.round(3), "Block tests on the main target: AUROC gain when added to income, and loss when removed from the full model (corrected resampled $t$-test).", "tab:s5b", size="\\tiny", long=True))
hp = pd.read_csv(O / "hyperparameter_grid.csv")[["model", "configuration"]]; hp.columns = ["Model", "Configuration in the grid"]
T.append(table(hp, "Hyperparameter grid searched by inner three-fold cross-validation in each training fold.", "tab:s5c"))
# S6 leave-country-out
lc = pd.read_csv(O / "leave_country_out.csv"); lc = lc[(lc.target == "A") & (lc.model == "catboost")][["line", "test_country", "set", "n_test", "positives", "suppressed", "auroc", "auroc_lo", "auroc_hi", "lift_20"]]
lc.columns = ["Threshold", "Test country", "Information", "n", "High cost", "Suppressed", "AUROC", "lo", "hi", "Lift 20%"]
T.append(table(lc.round(3), "Leave-one-country-out evaluation (CatBoost, low-income households). Results with fewer than 30 high-cost households are suppressed.", "tab:s6", size="\\tiny", long=True))
# S7 bill model
bm = pd.read_csv(O / "bill_model.csv"); bm = bm[bm.outcome == "heating bill"][["model", "households", "regions", "fixed_effects_k", "icc_without_climate", "icc_with_climate", "marginal_r2", "conditional_r2", "prv_climate", "hdd_coef", "hdd_se", "hdd_df", "hdd_p", "hdd_pct_per_10pct_colder", "perm_p_hdd"]]
bm.columns = ["Model", "Households", "Regions", "k", "ICC (no climate)", "ICC (climate)", "Marginal R2", "Conditional R2", "Region variance explained", "HDD elasticity", "SE", "df", "p", "% per 10% colder", "Permutation p"]
names = list(bm.Model); bm["Model"] = [f"M{k+1}" for k in range(len(bm))]
model_note = "; ".join(f"M{k+1}: {esc(n)}" for k, n in enumerate(names))
bm = bm.round(3).set_index("Model").T.reset_index().rename(columns={"index": "Statistic"})
T.append(table(bm, "Multilevel model of the log heating bill: random intercepts for regions, country fixed effects; climate slope with Satterthwaite degrees of freedom.", "tab:s7", size="\\tiny",
               note=model_note + ". Region variance explained: proportional reduction in the region-level variance when climate is added. Permutation p: (k+1)/(B+1) with B = 1,999."))
# S8 locked test
ft = pd.read_csv(O / "final_test.csv"); ft = ft[ft.model.isin(["catboost", "logit"])][["threshold", "model", "n_test_low_income", "positives", "auroc", "auroc_lo", "auroc_hi", "cv_auroc", "lift_20", "lift_20_lo", "lift_20_hi", "cv_lift_20"]]
ft.columns = ["Threshold", "Model", "n", "High cost", "AUROC test", "lo", "hi", "AUROC CV", "Lift test", "lo", "hi", "Lift CV"]
T.append(table(ft.round(3), "Second look at the held-out test partition (296 low-income households), frozen models.", "tab:s8",
               note="The partition was scored once before (20 September 2026) for an earlier four-country design; this is its second and final use."))
# S9 hidden energy poverty
he = pd.read_csv(O / "supplementary/hidden_ep.csv").dropna(subset=["hidden_ep_share"])
he = he[["threshold", "country", "n_low_income", "n_low_income_low_cost", "cold_among_low_cost", "hidden_ep_share", "lo", "hi", "cold_homes_missed_by_threshold"]]
he.columns = ["Threshold", "Country", "Low income", "Low income, low cost", "Cold homes", "Share cold", "lo", "hi", "Cold homes missed"]
T.append(table(he.round(3), "Hidden energy poverty: low-income, low-cost households reporting a winter indoor temperature of 19\\,$^\\circ$C or below (asked in Hungary and Spain only).", "tab:s9"))
# S10 corpus
c = pd.read_csv(ROOT / "qual/corpus.csv"); c = c[~c.status.str.startswith("candidate")][["doc_id", "country", "document", "date", "source_level", "status"]]
c.columns = ["ID", "Country", "Document", "Date", "Source", "Status"]
T.append(table(c, "Coded document corpus (19 documents; seven further documents identified but not coded are listed in Section 3.6). Search covered official journals, legal databases, ministry and regulator websites and the Energy Poverty Advisory Hub (accessed 16 December 2026).", "tab:s10",
               "lll L{6.3cm} l L{2.5cm} L{2.2cm}".replace("lll L", "ll L").replace(" l L{2.5cm}", " l L{2.5cm}"), size="\\tiny", long=True))
# S11 excerpts
ex = pd.read_csv(ROOT / "qual/excerpts.csv"); sh = pd.read_excel(ROOT / "qual/coding_sheet.xlsx", sheet_name="coding")
codes = sh[sh.coder_1 == 1].groupby("excerpt_id").code.apply(lambda s: ", ".join(s)).rename("Codes")
ex = ex.merge(codes, left_on="excerpt_id", right_index=True, how="left")[["excerpt_id", "doc_id", "page", "excerpt", "Codes"]]
ex.columns = ["ID", "Doc.", "Provision", "Excerpt (English)", "Codes"]
T.append(table(ex, "Coded excerpts with their codes (first author, with language-model assistance, checked against the source text).", "tab:s11", "lll L{8.2cm} L{3.2cm}", size="\\tiny", long=True))
# S12 strategies
st = json.loads((ROOT / "config/strategies.json").read_text())["strategies"]; rows = []
for name, sp in st.items():
    for cnd in sp["conditions"]:
        tests = cnd.get("all", [cnd]); txt = " and ".join(f"{t['variable']} {t['op']} {t['value']}" for t in tests)
        rows.append({"Strategy": name, "Country": ", ".join(cnd.get("countries", sp["countries"])), "Points": cnd.get("points", 1), "Condition": txt})
T.append(table(pd.DataFrame(rows), "National rules coded into survey variables (score by Eq.~5).", "tab:s12", "L{3.2cm} l c L{9cm}", size="\\tiny", long=True))
# S13 sensitivity of coded rules + consensus
rs = pd.read_csv(O / "extra_rule_sensitivity.csv").pivot_table(index=["strategy", "variant"], columns="line", values="lift").reset_index().round(2)
rs.columns = ["Strategy", "Variant", "R0", "R1", "R2", "R3"]
T.append(table(rs, "Sensitivity of the national rules: lift at a 20\\% budget when every income limit moves one bracket, or the floor-area condition is dropped.", "tab:s13"))
co = pd.read_csv(O / "extra_consensus.csv")[["budget", "strategy", "reached", "lift", "lo", "hi", "lift_max"]]
co.columns = ["Budget", "Strategy", "Reached", "Lift", "lo", "hi", "Highest possible"]
T.append(table(co.round(3), "Consensus target: households high-cost under at least three of the four thresholds (14.3\\% of low-income households); lift with 95\\% country-stratified bootstrap CI.", "tab:s13b"))
# S14 fairness
fa = pd.read_csv(O / "fairness.csv"); fa = fa[fa.line.isin(["R0", "R2"])][["line", "strategy", "group", "n", "energy_poor", "suppressed", "missed_rate_fnr", "leakage", "fnr_minus_everyone_else", "lo", "hi"]]
fa.columns = ["Threshold", "Strategy", "Group", "n", "High cost", "Suppressed", "Missed rate", "Leakage", "Missed minus rest", "lo", "hi"]
T.append(table(fa.round(3), "Error rates by group at a 20\\% budget (R0 and R2).", "tab:s14", size="\\tiny", long=True))

# S20 headline metrics
h = pd.read_csv(O / "headline_metrics.csv")
h["Threshold"] = h.threshold + np.where(h.tau.round(2) == 0.5, " (tau 0.50)", "")
h = h[["Threshold", "model", "n_high_cost", "auroc", "auroc_lo", "auroc_hi", "pr_auc", "pr_auc_lo", "pr_auc_hi", "prevalence", "pr_auc_ratio", "lift_10", "lift_20", "lift_30"]]
h.columns = ["Threshold", "Model", "High cost", "AUROC", "lo", "hi", "PR-AUC", "lo", "hi", "Prevalence", "PR-AUC / prev.", "Lift 10%", "Lift 20%", "Lift 30%"]
T.append(table(h.round(3), "Headline metrics, five countries pooled, low-income households. ``Income only (rule)'' ranks from the lowest income bracket upwards.", "tab:s20", size="\\tiny"))
# S21 country results
cr = pd.read_csv(O / "country_results.csv")
cr = cr[["threshold", "country", "model", "n_low_income", "n_high_cost", "status", "auroc", "auroc_lo", "auroc_hi", "pr_auc", "prevalence", "lift_20", "lift_20_lo", "lift_20_hi", "gain_auroc", "gain_auroc_lo", "gain_auroc_hi"]]
cr.columns = ["Threshold", "Country", "Model", "Low income", "High cost", "Status", "AUROC", "lo", "hi", "PR-AUC", "Prev.", "Lift 20%", "lo", "hi", "Gain over income", "lo", "hi"]
T.append(table(cr.round(3), "Results by country (CatBoost, out-of-fold; 95\\% CI from 1,000 stratified bootstrap replicates). Cells with fewer than 30 high-cost households are suppressed.", "tab:s21", size="\\tiny", long=True))
# S22 energy-specific validity (Hungary + Spain)
ve = pd.read_csv(O / "validity_energy.csv"); ve = ve[(ve.weighted == False) & (ve.country == "HU + ES")]
ve = ve[["criterion", "threshold", "n", "events", "or", "or_lo", "or_hi", "p", "p_holm", "p_holm_all_items", "gap_adj", "detectable_gap_80pct_power", "verdict"]]
ve.columns = ["Item", "Threshold", "n", "Events", "OR", "lo", "hi", "p", "p (Holm, item)", "p (Holm, all items)", "Adj. gap", "Detectable gap", "Verdict"]
T.append(table(ve.round(3), "Energy-specific validity in Hungary and Spain (low-income households; model of Eq.~4). Items: winter indoor temperature 19\\,$^\\circ$C or below; paying the heating bill is a problem; heats only rooms in use; burns waste to reduce the bill; dwelling too large with high heating costs.", "tab:s22", size="\\tiny", long=True))
(D / "tables.tex").write_text("\n".join(T)); print(len(T), "tables")
