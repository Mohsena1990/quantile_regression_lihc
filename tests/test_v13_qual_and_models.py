import importlib.util, sys
from pathlib import Path
import numpy as np, pandas as pd, pytest
R = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R / "scripts/v13"))


def _load(p, n):
    s = importlib.util.spec_from_file_location(n, R / p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


def test_kappa():
    K = _load("qual/kappa.py", "kappa_v13"); assert K.kappa([1, 1, 0, 0], [1, 1, 0, 0]) == 1; assert K.kappa([1, 1, 0, 0], [1, 0, 1, 0]) == pytest.approx(0)
    d = pd.DataFrame({"code": ["THRESHOLD"] * 5, "coder_1": [1, 0, 1, 0, 1], "coder_2": [1, 0, 1, 0, None]}); t = K.table(d, B=50).set_index("code"); assert t.loc["THRESHOLD", "double_coded"] == 4 and t.loc["THRESHOLD", "kappa"] == 1


def test_corpus_is_consistent():
    c = pd.read_csv(R / "qual/corpus.csv"); assert c.doc_id.is_unique; assert (c.url.notna() | c.status.str.startswith("MISSING")).all()


@pytest.fixture(scope="module")
def M():
    saved = {k: sys.modules.pop(k, None) for k in ("common", "models")}; m = _load("scripts/v13/models.py", "v13_models"); yield m
    for k, v in saved.items():
        sys.modules.pop(k, None)
        if v is not None: sys.modules[k] = v


def test_budget_selection_shares_ties(M):
    s = M.budget_select([3, 2, 2, 2, 1], 0.4); assert s.tolist() == pytest.approx([1, 1 / 3, 1 / 3, 1 / 3, 0]); r = M.budget_metrics([1, 1, 0, 0, 0], s); assert r["recall"] == pytest.approx((1 + 1 / 3) / 2) and r["precision"] == pytest.approx((4 / 3) / 2)
    c = M.select_by_country([9, 8, 7, 1, 2, 3], ["A"] * 3 + ["B"] * 3, 1 / 3); assert c.tolist() == [1, 0, 0, 0, 0, 1]


@pytest.mark.parametrize("kind", ["logit", "catboost", "xgboost"])
def test_tuned_model_learns_and_is_calibrated(M, kind):
    rng = np.random.default_rng(0); x = pd.DataFrame({"country": rng.choice(["A", "B"], 500), "v": rng.normal(size=500)}); x.loc[:9, "v"] = np.nan; p = 1 / (1 + np.exp(1.2 - 1.5 * x.v.fillna(0))); y = (rng.random(500) < p).astype(int)
    t = M.Tuned(kind, x, y, ["country", "v"], 1, tune=False); n = pd.DataFrame({"country": ["A", "NEW"], "v": [2.0, -2.0]}); q = t.proba(n); assert q[0] > q[1]; assert t.proba(x).mean() == pytest.approx(y.mean(), abs=0.08)
