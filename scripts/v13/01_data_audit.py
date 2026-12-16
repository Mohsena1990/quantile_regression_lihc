"""Task 1: sample flow, missingness, income brackets, survey weights, regions, bill-model sample.
The locked test partition is only COUNTED (number of households per country); none of its answers are read into an analysis."""
from common import *
import hashlib, platform, subprocess
import importlib.metadata as md
import statsmodels.formula.api as smf
from data.enable import COUNTRIES as CODES, HOUSEHOLD_SHEET

PKG = ["numpy", "pandas", "scipy", "scikit-learn", "statsmodels", "catboost", "xgboost", "shap", "ema_workbench", "matplotlib", "openpyxl", "joblib"]


def environment():
    sha = hashlib.sha256(RAW.read_bytes()).hexdigest()
    lines = [f"python {platform.python_version()}", f"platform {platform.platform()}", f"seed {SEED}"]
    lines += [f"{p}=={md.version(p)}" for p in PKG] + [f"raw file: {RAW.relative_to(ROOT)}", f"raw sha256: {sha}"]
    (OUT / "env.txt").write_text("\n".join(lines) + "\n"); print("\n".join(lines))


def sample_flow(raw, d):
    split = pd.read_csv(ROOT / "config/household_split_v1.csv", dtype={"UID": str})
    part = raw.UID.astype(str).map(split.set_index("UID").partition)
    five = raw.country.isin(COUNTRIES)
    steps = [("1 full ENABLE.EU household file (11 countries)", raw), ("2 five study countries", raw[five]),
             ("3 with a region code (NUTS1 and NUTS2)", raw[five & raw.NUTS1.notna() & raw.NUTS2.notna()]),
             ("4 locked test partition (20%, set aside)", raw[five & (part == "test")]),
             ("5 development partition (train + validation, 80%)", d), ("6a development: energy cost reported", d[d.cost.notna()]),
             ("6b development: income bracket reported", d[d.income_bracket.notna()]),
             ("7 analysis sample: income bracket and energy cost", d[d.cost.notna() & d.income_bracket.notna()]),
             ("7a of these low income (bracket <= 3)", d[d.cost.notna() & (d.income_bracket <= 3)])]
    rows = []
    for s, x in steps:
        n = x.country.value_counts()
        rows.append({"step": s, **{c: int(n.get(c, 0)) for c in COUNTRIES}, "five_countries": int(sum(n.get(c, 0) for c in COUNTRIES)),
                     "all_rows": len(x)})
    show(save(pd.DataFrame(rows), "sample_flow.csv"), "sample flow")


def missingness(d):
    d = d.copy()
    d["miss_income"], d["miss_cost"] = d.income_bracket.isna().astype(int), d.cost.isna().astype(int)
    d["miss_either"] = ((d.miss_income + d.miss_cost) > 0).astype(int)
    d["rural_village"] = d.rural
    rows = []
    for m in ("miss_income", "miss_cost", "miss_either"):
        for c in COUNTRIES + [ALL]:
            g = d if c == ALL else d[d.country == c]
            for v in ("respondent_age", "household_size", "H3", "rural_village"):
                a, b = g.loc[g[m] == 1, v].dropna(), g.loc[g[m] == 0, v].dropna()
                sd = np.sqrt((a.var() + b.var()) / 2)
                rows.append({"analysis": "standardised difference", "missing": m, "country": c, "variable": v, "n_missing": int(g[m].sum()),
                             "share_missing": g[m].mean(), "mean_missing": a.mean(), "mean_observed": b.mean(), "std_diff": (a.mean() - b.mean()) / sd})
        x = d.dropna(subset=["respondent_age", "household_size", "H3", "rural"]).copy()
        x["age10"] = x.respondent_age / 10
        f = smf.logit(f"{m} ~ age10 + household_size + H3 + rural + C(country)", x).fit(disp=0)
        ci = f.conf_int()
        for t in f.params.index:
            rows.append({"analysis": "logistic non-response model", "missing": m, "country": ALL, "variable": t, "n_missing": int(x[m].sum()), "n": len(x),
                         "odds_ratio": np.exp(f.params[t]), "or_lo": np.exp(ci.loc[t, 0]), "or_hi": np.exp(ci.loc[t, 1]),
                         "wald_chi2_1": (f.params[t] / f.bse[t]) ** 2, "p": f.pvalues[t], "pseudo_r2_mcfadden": f.prsquared,
                         "lr_chi2": f.llr, "lr_df": f.df_model, "lr_p": f.llr_pvalue})
    r = save(pd.DataFrame(rows), "missingness.csv")
    show(r[(r.analysis.str.startswith("stand")) & (r.country == ALL)][["missing", "variable", "share_missing", "mean_missing", "mean_observed", "std_diff"]], "missingness, all five")
    show(r[(r.analysis.str.startswith("log")) & (r.missing == "miss_either")][["variable", "odds_ratio", "or_lo", "or_hi", "p", "pseudo_r2_mcfadden"]], "non-response model")


def income(d):
    from lib.features.income import country_deciles
    rows, b = [], d[d.income_bracket.notna()]
    for c, g in b.groupby("country"):
        lo = g.income_bracket <= 3
        e = g[g.cost.notna()]; le = e.income_bracket <= 3
        cum = g.groupby("income_bracket").w.sum() / g.w.sum()
        med = national_median()[c]
        rows.append({"country": c, "n_income": len(g), "share_b1_3_unweighted": lo.mean(), "share_b1_3_weighted": np.average(lo, weights=g.w),
                     "share_b1_3_in_2278_unweighted": le.mean(), "share_b1_3_in_2278_weighted": np.average(le, weights=e.w),
                     "expected_if_true_deciles": 0.30, "sample_median_bracket": g.income_bracket.median(),
                     **{f"share_b{k}": cum.get(float(k), 0.0) for k in range(1, 11)},
                     "spearman_bracket_hhsize": g[["income_bracket", "household_size"]].corr("spearman").iloc[0, 1],
                     "share_pensioner_hh": g.pensioner_hh.mean(), "share_single_person": g.single_person.mean(),
                     "hardship_b1_3": g.loc[lo, "hardship"].mean(), "hardship_b4_10": g.loc[~lo, "hardship"].mean(),
                     "eurostat_D3_equiv_eur": country_deciles()[c][2], "eurostat_median_equiv_eur": med, "modal_bracket": g.income_bracket.mode().iloc[0]})
    r = save(pd.DataFrame(rows), "income_brackets.csv")
    show(r[["country", "n_income", "share_b1_3_unweighted", "share_b1_3_weighted", "share_b1_3_in_2278_unweighted", "share_b1_3_in_2278_weighted", "spearman_bracket_hhsize", "share_pensioner_hh", "hardship_b1_3", "hardship_b4_10"]], "income brackets")


def weights(raw, d):
    rows = []
    for c, g in raw[raw.country.isin(COUNTRIES)].groupby("country"):
        w = g.w
        rows.append({"country": c, "n_full_sample": len(g), "sum_w": w.sum(), "mean": w.mean(), "sd": w.std(), "min": w.min(), "p05": w.quantile(.05),
                     "median": w.median(), "p95": w.quantile(.95), "max": w.max(), "distinct_values": int(w.round(6).nunique()),
                     "kish_deff": len(g) * (w ** 2).sum() / w.sum() ** 2, "effective_n": w.sum() ** 2 / (w ** 2).sum(), "constant": bool(w.nunique() == 1)})
    x = d.copy(); x["age_band"] = pd.cut(x.respondent_age, [0, 35, 50, 65, 120]).astype(str)
    for r in rows:                                               # what drives the weight: R2 of w on respondent / area cells
        g = x[x.country == r["country"]].dropna(subset=["gender", "area_type"])
        r["r2_w_on_gender_age_area_region"] = np.nan if r["constant"] else smf.ols("w ~ C(gender):C(age_band) + C(area_type) + C(region)", g).fit().rsquared
    show(save(pd.DataFrame(rows), "weights.csv"), "survey weight w")


def regions(raw, d):
    lab = d[d.cost.notna() & d.income_bracket.notna()]
    rows = []
    for scope, x in (("development", d), ("analysis sample (2,278)", lab)):
        for c in COUNTRIES + [ALL]:
            g = x if c == ALL else x[x.country == c]
            for lvl, col in (("NUTS2 (region predictor)", "region"), ("climate region (NUTS3; Poland NUTS2)", "climate_region")):
                n = g[col].value_counts()
                rows.append({"scope": scope, "country": c, "level": lvl, "regions": len(n), "min_households": n.min(), "median_households": n.median(),
                             "max_households": n.max(), "regions_lt10": int((n < 10).sum()), "households_in_lt10": int(n[n < 10].sum())})
    heat = d[(d.heating_cost_eur > 0)]; tot = d[d.cost > 0]
    for nm, g in (("heating-bill model, five countries", heat), ("total-bill model, five countries", tot)):
        rows.append({"scope": nm, "country": ALL, "level": "climate region (NUTS3; Poland NUTS2)", "regions": g.climate_region.nunique()})
    rc = pd.read_parquet(ROOT / "artifacts/climate/b2/region_climate.parquet"); rx = pd.read_parquet(ROOT / "artifacts/climate/b2/region_climate_extra.parquet")
    rows += [{"scope": "regions with downloaded climate, five countries", "country": ALL, "level": "climate region (NUTS3; Poland NUTS2)", "regions": len(rc)},
             {"scope": "regions with downloaded climate, + DE NO RS UA", "country": "nine countries", "level": "mixed (NUTS1-3, oblast)", "regions": len(rc) + len(rx)}]
    r = save(pd.DataFrame(rows), "regions.csv"); show(r, "regions")
    det = lab.groupby(["country", "region"]).size().rename("households").reset_index()
    save(det, "regions_households_nuts2.csv")
    save(lab.groupby(["country", "climate_region"]).size().rename("households").reset_index(), "regions_households_climate.csv")


def bill_sample(d):
    rows = []
    for c in COUNTRIES + [ALL]:
        g = d if c == ALL else d[d.country == c]
        h, t = g.heating_cost_eur, g.cost
        rows.append({"country": c, "development": len(g), "heating_reported": int(h.notna().sum()), "heating_zero_or_negative": int((h <= 0).sum()),
                     "heating_model_n": int((h > 0).sum()), "electricity_reported": int(g.electricity_cost_eur.notna().sum()),
                     "total_bill_model_n": int((t > 0).sum()), "heating_model_without_income": int(((h > 0) & g.income_bracket.isna()).sum()),
                     "heating_model_without_total": int(((h > 0) & ~(t > 0)).sum()), "analysis_sample": int((t.notna() & g.income_bracket.notna()).sum())})
    show(save(pd.DataFrame(rows), "bill_model_sample.csv"), "bill model sample (explains 2,904 / 2,845)")


def composition():
    """Does the respondent fit an age-sex cell of their own household? Codebook column order against the age-major order."""
    from lib.identification.data import load_development_frame
    r = load_development_frame(); x = r[S1].apply(pd.to_numeric, errors="coerce").fillna(0)
    band = np.where(r.respondent_age < 18, 0, np.where(r.respondent_age <= 65, 1, 2))
    ok = r.respondent_age.notna() & r.gender.notna() & ~r.respondent_age.between(64, 67)          # ages at the band edge left out
    cell = {(g, b): f"S1{'A' if g == 'Female' else 'B'}c{b + 1}" for g in ("Female", "Male") for b in range(3)}
    d, rows = load_dev(), []
    for c in COUNTRIES:
        i = r.index[ok & (r.country == c)]; g = d[d.country == c]
        rows.append({"country": c, "respondents_tested": len(i), "fit_codebook_order": np.mean([x.at[k, cell[(r.gender[k], band[k])]] > 0 for k in i]),
                     "fit_age_major_order": np.mean([x.at[k, PL_STORED_AS[cell[(r.gender[k], band[k])]]] > 0 for k in i]), "corrected_in_v13": c == "Poland",
                     "mean_children_v12": g.children_count_v12.mean(), "mean_children_v13": g.children_count.mean(),
                     "mean_65plus_v12": g.elderly_count_v12.mean(), "mean_65plus_v13": g.elderly_count.mean()})
    show(save(pd.DataFrame(rows), "composition_check.csv"), "S1 column order")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    environment()
    raw = pd.read_excel(RAW, sheet_name=HOUSEHOLD_SHEET, usecols=["UID", "Country", "NUTS1", "NUTS2", "NUTS3", "w"])
    raw["country"] = raw.Country.map(CODES)
    d = load_dev(refresh=True)
    sample_flow(raw, d); missingness(d); income(d); weights(raw, d); regions(raw, d); bill_sample(d); composition()
