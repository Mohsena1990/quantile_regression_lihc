"""Cohen's kappa per code from qual/coding_sheet.xlsx (rows = excerpt x code, coder_1 / coder_2 = 0 or 1), with a bootstrap 95% CI.
Writes qual/kappa.csv. Rows that one coder has not filled are counted and left out; kappa is undefined if a coder never varies."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
CODES = ["B_INCOME", "B_HOUSEHOLD", "B_DWELLING", "B_HEATING", "B_REGION", "B_CLIMATE", "THRESHOLD", "ELIGIBILITY", "MONITORING", "SUPPORT_SIZE"]


def kappa(a, b) -> float:
    a, b = np.asarray(a, int), np.asarray(b, int); po = np.mean(a == b); pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean()); return np.nan if pe == 1 else (po - pe) / (1 - pe)


def table(d: pd.DataFrame, B: int = 2000, seed: int = 20261216) -> pd.DataFrame:
    rows = []; d = d.copy()
    for c in ("coder_1", "coder_2"): d[c] = pd.to_numeric(d[c], errors="coerce")
    if d[["coder_1", "coder_2"]].stack().isin([0, 1]).all() is np.False_: raise SystemExit("coder columns may only hold 0 or 1")
    for c in CODES:
        g = d[d.code == c]; x = g.dropna(subset=["coder_1", "coder_2"]); row = {"code": c, "rows": len(g), "double_coded": len(x)}
        if len(x):
            a, b = x.coder_1.to_numpy(int), x.coder_2.to_numpy(int); rng = np.random.default_rng(seed); bs = [kappa(a[i], b[i]) for i in (rng.integers(0, len(a), len(a)) for _ in range(B))]
            row.update(agreement=np.mean(a == b), kappa=kappa(a, b), lo=np.nanpercentile(bs, 2.5) if np.isfinite(bs).any() else np.nan, hi=np.nanpercentile(bs, 97.5) if np.isfinite(bs).any() else np.nan)
        rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    h = Path(__file__).parent; d = pd.read_excel(h / "coding_sheet.xlsx", sheet_name="coding")
    if d[["coder_1", "coder_2"]].dropna().empty: sys.exit("no row is coded by both coders yet")
    t = table(d); t.to_csv(h / "kappa.csv", index=False); print(t.round(3).to_string(index=False))
