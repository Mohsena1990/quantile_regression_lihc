"""v13 shared definitions: data, cost thresholds at matched prevalence, income definitions, inference, figure style.

Cost thresholds (per household, EUR; high cost HC = cost > threshold)
  R0  fixed spending line        R1  energy burden line
  R2  need line (quantile regression on dwelling + household)        R3  R2 + heating / cooling degree days
Matched prevalence (main comparison): every threshold is scaled by one factor per country so that exactly 20% of the country's
labelled households are high cost. The need lines start from tau = 0.80 (pre-specified to match R0 / R1). `R2_50` / `R3_50` are the
unscaled conditional medians (Hills' typical required cost), the main NEED definition. tau is never selected on an outcome.
Income definitions: a = bracket <= 3; b = bottom 30% of the country's sample (weighted); c = equivalised income < 60% of median.
Only development households are loaded here (train + validation); the locked test partition is read by 12_final_test.py alone.
"""
from __future__ import annotations
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ["CUDA_VISIBLE_DEVICES"] = ""          # CPU only: XGBoost workers crash (segfault) when many processes open the GPU driver
import sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from lib.identification.lines import eligible, expenditure_threshold

SEED = 20261216
OUT = ROOT / "outputs/v13"
CACHE = OUT / "cache"
RAW = ROOT / "data/raw/ENABLE.EU_dataset_survey of households.xlsx"
N_JOBS = int(os.environ.get("V13_JOBS", "8"))
COUNTRIES = ["Bulgaria", "Hungary", "Italy", "Poland", "Spain"]
ALL = "All five"
RSPEC = {"R0": "p80", "R1": "burden", "R2": "needqr_noclim", "R3": "needqr"}
RNAME = {"R0": "R0 fixed spending", "R1": "R1 energy burden", "R2": "R2 need line", "R3": "R3 need line + climate"}
TARGET_SHARE = 0.20
TAU_MATCH = 0.80
TAU_HILLS = 0.50
MIN_POS = 30                                    # country metrics are suppressed below this many positives
DELTA = 0.02                                    # smallest effect of interest (AUROC / balanced accuracy)
EXTRA_ITEMS = ["C1A", "C3", "C4E", "C5B"]       # comfort / bill items, asked in Hungary and Spain only (of the five)
ORDER = ["I", "H", "D", "S", "R", "C"]
BLOCKS = {                                      # identical to v12
    "I": ["income_bracket"],
    "H": ["household_size", "children_share", "elderly_share", "single_person", "elderly_alone", "respondent_age",
          "employment_status", "education_level"],
    "D": ["H3", "H1", "H2", "insulation_count", "no_insulation"],
    "S": ["heating_strategy", "primary_heating_fuel", "solid_fuel_share", "electric_heating_share", "gas_heating_share",
          "district_heating_share", "n_heating_sources", "has_heat_pump_heating", "old_appliance_count", "has_portable_heater",
          "has_electric_water_heater", "has_air_conditioning", "incandescent_level"],
    "R": ["region", "area_type"],
    "C": ["hdd_hs1617", "cdd_s2017", "heatwave_days", "tropical_nights", "cold_spell_max", "hdd_normal"],
}
BLOCK_NAME = {"I": "Income", "H": "Household", "D": "Dwelling", "S": "Heating system & fuel", "R": "Region", "C": "Climate"}
NOMINAL = {"country", "region", "H1", "employment_status", "heating_strategy", "primary_heating_fuel"}


def feats(blocks) -> list[str]:
    return ["country"] + [f for b in ORDER if b in blocks for f in BLOCKS[b]]


# ---- Polish household composition ----------------------------------------------------------------------------------------------
# The codebook orders the S1 counts by gender, then age (women <18, 18-65, 65+, men <18, 18-65, 65+). The Polish rows are stored by
# age, then gender (women <18, men <18, women 18-65, men 18-65, women 65+, men 65+): under the codebook order only 29% of Polish
# respondents fit an age-sex cell of their own household, under the age-major order 96% (other countries: codebook 72-97%, age-major
# 20-29%; outputs/v13/composition_check.csv). v12 used the codebook order for Poland. Corrected here, not in lib/, so that v12 still
# reproduces the submitted draft. Household size (a sum) and the cost thresholds are not affected.
S1 = ["S1Ac1", "S1Ac2", "S1Ac3", "S1Bc1", "S1Bc2", "S1Bc3"]
PL_STORED_AS = {"S1Ac1": "S1Ac1", "S1Bc1": "S1Ac2", "S1Ac2": "S1Ac3", "S1Bc2": "S1Bc1", "S1Ac3": "S1Bc2", "S1Bc3": "S1Bc3"}   # true cell -> column


def fix_composition(d: pd.DataFrame) -> pd.DataFrame:
    from lib.features.income import equivalence_scale, income_eur
    d = d.copy()
    x = d[S1].apply(pd.to_numeric, errors="coerce")
    pl = d.country == "Poland"
    d[S1] = x.astype(float)
    for true, col in PL_STORED_AS.items():
        d.loc[pl, true] = x.loc[pl, col].astype(float)
    size = d.household_size
    for name, cols in (("children_count", ["S1Ac1", "S1Bc1"]), ("working_age_count", ["S1Ac2", "S1Bc2"]), ("elderly_count", ["S1Ac3", "S1Bc3"])):
        d[f"{name}_v12"] = d[name]
        d.loc[pl, name] = d.loc[pl, cols].sum(axis=1, min_count=1)
    for c in ("children_share", "elderly_share", "elderly_alone"):
        d[f"{c}_v12"] = d[c]
    d["children_share"], d["elderly_share"] = d.children_count / size, d.elderly_count / size
    d["elderly_alone"] = (d.elderly_count == size).astype(float).where(size.notna())
    inc = income_eur(d.income_bracket, d.country, equivalence_scale(d.working_age_count + d.elderly_count, d.children_count))
    d["income_eur_total"], d["income_eur_equiv"] = inc.income_eur_total, inc.income_eur_equiv
    return d


# ---- data -------------------------------------------------------------------------------------------------------------------
def prepare_frame(d: pd.DataFrame) -> pd.DataFrame:
    """Cleans the extra items and adds the subgroup flags used by the rules and the fairness analysis."""
    d = d.copy()
    num = {c: pd.to_numeric(d[c], errors="coerce") for c in EXTRA_ITEMS if c in d}
    d["cold_home"] = num["C1A"].where(num["C1A"].between(1, 5)).ge(4).astype(float).where(num["C1A"].between(1, 5))
    d["bill_problem"] = num["C5B"].where(num["C5B"].between(1, 5)).le(2).astype(float).where(num["C5B"].between(1, 5))
    d["partial_heating"] = num["C3"].where(num["C3"].isin([1, 2])).eq(2).astype(float).where(num["C3"].isin([1, 2]))
    d["hardship"] = (d.S8 >= 3).astype(float).where(d.S8.notna())
    d["aid"] = d["S7"]
    adults = d.working_age_count.fillna(0) + d.elderly_count.fillna(0)
    d["pensioner_hh"] = (d.elderly_count.fillna(0) > 0).astype(int)
    d["children_hh"] = (d.children_count.fillna(0) > 0).astype(int)
    d["single_parent"] = ((adults == 1) & (d.children_count.fillna(0) > 0)).astype(int)
    d["rural"] = (d.area_type >= 4).astype(float).where(d.area_type.notna())
    return d


def load_dev(refresh: bool = False) -> pd.DataFrame:
    f = CACHE / "dev.pkl"
    if f.exists() and not refresh:
        return pd.read_pickle(f)
    from data.enable import HOUSEHOLD_SHEET
    from lib.identification.data import load_development_frame
    d = load_development_frame()
    extra = pd.read_excel(RAW, sheet_name=HOUSEHOLD_SHEET, usecols=["UID"] + EXTRA_ITEMS)
    d = d.drop(columns=[c for c in EXTRA_ITEMS if c in d]).merge(extra, on="UID", how="left", validate="one_to_one")
    heat = pd.read_parquet(ROOT / "artifacts/data/energy_cost_study.parquet")[["UID", "heating_cost_eur", "electricity_cost_eur"]]
    d = prepare_frame(fix_composition(d.merge(heat, on="UID", how="left", validate="one_to_one")))
    CACHE.mkdir(parents=True, exist_ok=True)
    d.to_pickle(f)
    return d


# ---- income side ------------------------------------------------------------------------------------------------------------
def national_median() -> dict[str, float]:
    from lib.features.income import country_deciles
    return {c: float(v[4]) for c, v in country_deciles().items()}


def weighted_bottom(e: pd.DataFrame, share: float = 0.30) -> pd.Series:
    """Bottom `share` of each country's sample by income bracket, ties in a bracket ordered by equivalised income, weighted by w.
    Households tied on both are taken together; the cut is the attainable cumulative share closest to `share`."""
    out = pd.Series(0, index=e.index)
    for _, g in e.groupby("country"):
        key = g.income_bracket * 1e7 + g.income_eur_equiv.fillna(g.income_eur_equiv.median())
        cum = g.w.groupby(key).sum().sort_index().cumsum() / g.w.sum()
        out[g.index] = (key <= (cum - share).abs().idxmin()).astype(int)
    return out


def low_income(e: pd.DataFrame, definition: str = "a") -> pd.Series:
    if definition == "a":
        return (e.income_bracket <= 3).astype(int)
    if definition == "b":
        return weighted_bottom(e)
    if definition == "c":
        return (e.income_eur_equiv < 0.60 * e.country.map(national_median())).astype(int)
    raise ValueError(definition)


INCOME_DEFS = {"a": "bracket <= 3", "b": "bottom 30% (weighted)", "c": "equivalised < 60% median"}


# ---- cost side --------------------------------------------------------------------------------------------------------------
def calibration_factor(cost: pd.Series, thr: pd.Series, share: float) -> float:
    """Factor k such that cost > k * thr for `share` of the households (to the nearest household)."""
    ratio = np.sort((cost / thr.clip(lower=1.0)).to_numpy())[::-1]
    n_hc = int(round(share * len(ratio)))
    if n_hc <= 0:
        return float(ratio[0])
    if n_hc >= len(ratio):
        return 0.0
    return float((ratio[n_hc - 1] + ratio[n_hc]) / 2)


def matched(e: pd.DataFrame, thr: pd.Series, share: float = TARGET_SHARE) -> tuple[pd.Series, dict]:
    out, k = pd.Series(np.nan, index=e.index), {}
    for c, g in e.groupby("country"):
        k[c] = calibration_factor(g.cost, thr[g.index], share)
        out[g.index] = thr[g.index].clip(lower=1.0) * k[c]
    return out, k


def label_frame(dev: pd.DataFrame, rule: str, tau: float = TAU_MATCH, match: bool = True, income: str = "a",
                share: float = TARGET_SHARE) -> pd.DataFrame:
    fam = RSPEC[rule]
    e = eligible(dev, "burden")                                 # the same 2,278 households for every threshold
    thr = expenditure_threshold(e, fam, tau)
    if match:
        thr, _ = matched(e, thr, share)
    e["thr"] = thr
    e["hc"] = (e.cost > e.thr).astype(int)
    e["li"] = low_income(e, income)
    e["y4"] = e.li + 2 * e.hc
    return e.reset_index(drop=True)


def all_labels(dev: pd.DataFrame, income: str = "a", hills: bool = True) -> dict[str, pd.DataFrame]:
    L = {r: label_frame(dev, r, income=income) for r in RSPEC}
    if hills:
        for r in ("R2", "R3"):
            L[f"{r}_50"] = label_frame(dev, r, tau=TAU_HILLS, match=False, income=income)
    return L


# ---- climate placebo ----------------------------------------------------------------------------------------------------------
def placebo_climate(frame: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Every climate region receives the climate of another climate region of the same country (derangement)."""
    rng, f, cv = np.random.default_rng(seed), frame.copy(), BLOCKS["C"]
    f[cv] = f[cv].astype(float)
    for _, g in frame.groupby("country"):
        regs = np.array(sorted(g.climate_region.dropna().unique()))
        perm = rng.permutation(len(regs))
        while len(regs) > 1 and np.any(perm == np.arange(len(regs))):
            perm = rng.permutation(len(regs))
        clim = g.groupby("climate_region")[cv].first()
        f.loc[g.index, cv] = clim.reindex(g.climate_region.map(dict(zip(regs, regs[perm])))).to_numpy(float)
    return f


# ---- inference ----------------------------------------------------------------------------------------------------------------
def nb_ttest(diff, test_train_ratio: float, margin: float = DELTA) -> dict:
    """Corrected resampled t-test (Nadeau & Bengio 2003) on J fold differences + TOST against +-margin."""
    d = np.asarray(diff, float); d = d[np.isfinite(d)]
    J, df = len(d), len(d) - 1
    m, se = d.mean(), np.sqrt(d.var(ddof=1) * (1 / J + test_train_ratio))
    if se == 0:
        return dict(diff=m, se=0.0, lo=m, hi=m, t=np.nan, df=df, p=1.0, p_tost=0.0 if abs(m) < margin else 1.0, p_greater=1.0)
    q = stats.t.ppf(0.975, df)
    p_tost = max(stats.t.sf((m + margin) / se, df), stats.t.cdf((m - margin) / se, df))
    return dict(diff=m, se=se, lo=m - q * se, hi=m + q * se, t=m / se, df=df, p=2 * stats.t.sf(abs(m / se), df),
                p_tost=p_tost, p_greater=stats.t.sf(m / se, df))


def holm(p) -> np.ndarray:
    p = np.asarray(p, float); ok = np.isfinite(p); out = np.full(len(p), np.nan)
    q = p[ok]; o = np.argsort(q); m = len(q)
    adj = np.minimum(np.maximum.accumulate(q[o] * (m - np.arange(m))), 1.0)
    r = np.empty(m); r[o] = adj; out[ok] = r
    return out


def cluster_boot_indices(frame: pd.DataFrame, cluster: str, B: int, seed: int) -> list[np.ndarray]:
    """Household indices of B bootstrap samples that draw whole clusters with replacement within each country."""
    rng = np.random.default_rng(seed)
    pos = {c: [np.where((frame.country == c) & (frame[cluster] == r))[0] for r in sorted(frame.loc[frame.country == c, cluster].dropna().unique())]
           for c in sorted(frame.country.unique())}
    return [np.concatenate([g[i] for g in pos.values() for i in rng.integers(0, len(g), len(g))]) for _ in range(B)]


def cohen_h(p1: float, p2: float) -> float:
    return float(2 * np.arcsin(np.sqrt(p1)) - 2 * np.arcsin(np.sqrt(p2)))


# ---- output -------------------------------------------------------------------------------------------------------------------
def save(df: pd.DataFrame, name: str) -> pd.DataFrame:
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / name, index=False)
    print(f"[saved] outputs/v13/{name}  ({len(df)} rows)")
    return df


COL = {"R0": "#7f7f7f", "R1": "#eda100", "R2": "#2a78d6", "R3": "#1baf7a"}


def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "legend.fontsize": 9, "xtick.labelsize": 9,
                         "ytick.labelsize": 9, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
                         "axes.grid": True, "grid.color": "#e6e6e3", "grid.linewidth": 0.6, "axes.axisbelow": True})
    return plt


def save_fig(fig, name: str):
    """Saved at exactly the figure's own size (7.0 in wide), so the text keeps its point size in print."""
    fig.savefig(OUT / f"{name}.pdf"); fig.savefig(OUT / f"{name}.png", dpi=200)
    print(f"[saved] outputs/v13/{name}.pdf")


def show(df: pd.DataFrame, title: str = "", nd: int = 3):
    with pd.option_context("display.width", 230, "display.max_columns", 40, "display.max_rows", 200, "display.max_colwidth", 60):
        print(f"\n== {title}\n{df.round(nd).to_string(index=False)}")
