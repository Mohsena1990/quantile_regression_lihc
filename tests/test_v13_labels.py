"""v13: label construction (income definitions), matched-prevalence calibration and the inference helpers."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/v13"))
import importlib.util
_s = importlib.util.spec_from_file_location("v13_common", Path(__file__).resolve().parents[1] / "scripts/v13/common.py")
C = importlib.util.module_from_spec(_s); _s.loader.exec_module(C)


@pytest.fixture
def toy():
    rng = np.random.default_rng(3); n = 600
    d = pd.DataFrame({"country": np.where(np.arange(n) < n // 2, "Bulgaria", "Italy"), "H3": rng.integers(1, 7, n),
                      "household_size": rng.integers(1, 6, n), "H1": rng.integers(1, 5, n), "H2": rng.integers(1, 9, n),
                      "insulation_count": rng.integers(0, 4, n), "hdd_hs1617": rng.normal(2500, 300, n),
                      "cdd_s2017": rng.normal(100, 20, n), "income_bracket": rng.integers(1, 11, n).astype(float),
                      "w": rng.uniform(0.5, 2, n)})
    d["cost"] = np.exp(6 + 0.25 * d.H3 + rng.normal(0, 0.4, n))
    d["income_eur_total"] = 3000 * d.income_bracket
    d["income_eur_equiv"] = d.income_eur_total / (1 + 0.5 * (d.household_size - 1))
    return d


@pytest.mark.parametrize("rule", ["R0", "R1", "R2", "R3"])
@pytest.mark.parametrize("share", [0.10, 0.20, 0.35])
def test_matched_prevalence_is_exact_in_every_country(toy, rule, share):
    e = C.label_frame(toy, rule, share=share)
    assert np.allclose(e.groupby("country").hc.mean(), share, atol=1 / 300 + 1e-9)
    assert ((e.cost > e.thr).astype(int) == e.hc).all()


def test_matching_keeps_the_order_of_households(toy):
    raw, adj = C.label_frame(toy, "R2", match=False), C.label_frame(toy, "R2")
    for c in ("Bulgaria", "Italy"):
        a, b = raw[raw.country == c], adj[adj.country == c]
        assert (b.thr / a.thr).std() == pytest.approx(0, abs=1e-9)          # one factor per country


def test_calibration_factor_edges():
    cost, thr = pd.Series([1.0, 2, 3, 4, 5]), pd.Series(np.ones(5))
    assert (cost > C.calibration_factor(cost, thr, 0.4)).sum() == 2
    assert (cost > C.calibration_factor(cost, thr, 0.0)).sum() == 0
    assert (cost > C.calibration_factor(cost, thr, 1.0)).sum() == 5


def test_income_definitions(toy):
    assert (C.low_income(toy, "a") == (toy.income_bracket <= 3)).all()
    b = C.low_income(toy, "b")
    for c, g in toy.groupby("country"):
        assert np.average(b[g.index], weights=g.w) == pytest.approx(0.30, abs=0.03)
        assert g.income_bracket[b[g.index] == 1].max() <= g.income_bracket[b[g.index] == 0].min()   # never skips a bracket
    med = toy.country.map(C.national_median())
    assert (C.low_income(toy, "c") == (toy.income_eur_equiv < 0.6 * med)).all()


def test_quadrant_code(toy):
    e = C.label_frame(toy, "R0")
    assert (e.y4 == e.li + 2 * e.hc).all() and set(e.y4) <= {0, 1, 2, 3}


def test_nadeau_bengio_and_tost():
    d = np.array([0.03, 0.01, 0.02, 0.04, 0.00] * 3)
    r = C.nb_ttest(d, 0.25)
    assert r["df"] == 14
    assert r["se"] == pytest.approx(np.sqrt(d.var(ddof=1) * (1 / 15 + 0.25)))
    assert r["se"] > d.std(ddof=1) / np.sqrt(15)                             # wider than the naive t-test
    tiny = C.nb_ttest(np.random.default_rng(0).normal(0, 0.002, 15), 0.25)
    assert tiny["p_tost"] < 0.05


def test_holm():
    assert np.allclose(C.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


def test_placebo_moves_climate_within_country(toy):
    d = toy.copy(); d["climate_region"] = d.country.str[:2] + (np.arange(len(d)) % 5).astype(str)
    code = {r: i for i, r in enumerate(sorted(d.climate_region.unique()))}
    for v in C.BLOCKS["C"]:
        d[v] = d.climate_region.map(code).astype(float)
    p = C.placebo_climate(d, 1)
    assert (p.hdd_normal != d.hdd_normal).all()
    assert p.groupby("climate_region").hdd_normal.nunique().eq(1).all()
    assert p[p.country == "Bulgaria"].hdd_normal.max() < p[p.country == "Italy"].hdd_normal.min()


def test_polish_composition_is_remapped_and_others_untouched():
    n = 2
    row = {"S1Ac1": 1, "S1Ac2": 0, "S1Ac3": 1, "S1Bc1": 1, "S1Bc2": 1, "S1Bc3": 0}          # Poland: 1 girl, 1 woman, 1 man, 1 woman 65+
    d = pd.DataFrame({k: [v] * n for k, v in row.items()}); d["country"] = ["Poland", "Italy"]
    d["household_size"], d["income_bracket"] = 4.0, 3.0
    d["children_count"], d["working_age_count"], d["elderly_count"] = 2.0, 1.0, 1.0            # codebook reading (A1+B1, A2+B2, A3+B3)
    d["children_share"], d["elderly_share"], d["elderly_alone"] = 0.5, 0.25, 0.0
    f = C.fix_composition(d)
    assert f.loc[0, ["children_count", "working_age_count", "elderly_count"]].tolist() == [1, 2, 1]
    assert f.loc[1, ["children_count", "working_age_count", "elderly_count"]].tolist() == [2, 1, 1]
    assert f.loc[0, S1 := C.S1].sum() == 4
