"""Country policy rules from config/strategies.json: format check, loading and scoring. Format: qual/strategies_schema.md.
Run `make check-strategies` (or python scripts/v13/strategies.py [file]) to check a file without running any analysis."""
import json, sys
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[2]; FILE = ROOT / "config/strategies.json"
COUNTRIES = ["Bulgaria", "Hungary", "Italy", "Poland", "Spain"]
BUILT_IN = ["random", "income only", "scheme rule (income + type)", "income + type (logit, retrained)", "income + fuel (logit, retrained)", "all blocks (logit, retrained)", "tree, depth 3 (fixed)", "full model CatBoost (fixed)"]
FUELS = ["electricity", "district_heating", "gas_lpg", "wood", "coal_coke", "pellets", "fuel_oil", "waste", "biomass", "heat_pump", "other"]
CODES = {"income_bracket": range(1, 11), "pensioner_hh": (0, 1), "children_hh": (0, 1), "single_parent": (0, 1), "rural": (0, 1), "area_type": range(1, 6), "employment_status": range(1, 7), "H1": range(1, 5), "H2": range(1, 9), "H3": range(1, 7), "insulation_count": range(0, 4)}
NUMBERS = ["income_eur_total", "income_eur_equiv", "household_size", "children_count", "elderly_count", "respondent_age", "hdd_normal"]   # any number >= 0
TEXT = {"primary_heating_fuel": FUELS, "region": None}                                                                # region: NUTS2 codes of the five countries
UNORDERED = {"employment_status", "H1", "primary_heating_fuel", "region"}                                              # only == and in
OPS = {"<=": lambda a, b: a <= b, ">=": lambda a, b: a >= b, "==": lambda a, b: a == b, "in": lambda a, b: a.isin(b)}
PREFIX = {"Bulgaria": "BG", "Hungary": "HU", "Italy": "IT", "Poland": "PL", "Spain": "ES"}


def _num(v): return isinstance(v, (int, float)) and not isinstance(v, bool) and v == v


def _countries(v, where, err):
    if not isinstance(v, list) or not v or any(c not in COUNTRIES for c in v): err.append(f"{where}: `countries` must be a non-empty list from {COUNTRIES}")


def _test(c, where, err):
    var, op, val = c.get("variable"), c.get("op"), c.get("value")
    if var not in {**CODES, **TEXT} and var not in NUMBERS: err.append(f"{where}: unknown variable {var!r}"); return
    if op not in OPS: err.append(f"{where}: `op` must be one of {list(OPS)}, got {op!r}"); return
    if var in UNORDERED and op not in ("==", "in"): err.append(f"{where}: {var} has no order, use == or in")
    if (op == "in") != isinstance(val, list) or val == []: err.append(f"{where}: `value` must be a non-empty list with `in` and a single value otherwise"); return
    for v in val if op == "in" else [val]:
        if var in NUMBERS: ok = _num(v) and v >= 0
        elif var in CODES: ok = _num(v) and v in CODES[var]
        elif var == "region": ok = isinstance(v, str) and len(v) == 4 and v[:2] in PREFIX.values()
        else: ok = isinstance(v, str) and v in FUELS
        if not ok: err.append(f"{where}: value {v!r} is not allowed for {var}")


def check(z, docs=None) -> list[str]:
    """All problems found; an empty list means the file loads."""
    err = []
    if not isinstance(z, dict) or not isinstance(z.get("strategies"), dict) or not z["strategies"]: return ["top level: `strategies` must be a non-empty object {name: strategy}"]
    err += [f"top level: unknown field {k!r}" for k in set(z) - {"version", "note", "strategies"}]
    for n, s in z["strategies"].items():
        if n in BUILT_IN or not n.strip(): err.append(f"{n!r}: name is empty or already used by a built-in strategy")
        if not isinstance(s, dict): err.append(f"{n}: must be an object"); continue
        err += [f"{n}: unknown field {k!r}" for k in set(s) - {"source_doc_id", "source_excerpt_id", "countries", "conditions", "note"}]
        _countries(s.get("countries"), n, err); own = s["countries"] if isinstance(s.get("countries"), list) else []
        for k in ("source_doc_id", "source_excerpt_id"):
            v = s.get(k); v = [v] if isinstance(v, str) else v
            if not isinstance(v, list) or not v or any(not isinstance(i, str) or not i.strip() for i in v): err.append(f"{n}: `{k}` must be a text or a list of texts, not empty")
            elif k == "source_doc_id" and docs is not None: err += [f"{n}: source_doc_id {i!r} is not in qual/corpus.csv" for i in v if i not in docs]
        cs = s.get("conditions")
        if not isinstance(cs, list) or not cs: err.append(f"{n}: `conditions` must be a non-empty list"); continue
        covered = set()
        for i, c in enumerate(cs, 1):
            w = f"{n}, condition {i}"
            if not isinstance(c, dict): err.append(f"{w}: must be an object"); continue
            group = "all" in c; err += [f"{w}: unknown field {k!r}" for k in set(c) - ({"all", "points", "countries", "note"} if group else {"variable", "op", "value", "points", "countries", "note"})]
            p = c.get("points", 1)
            if not _num(p) or p != int(p) or not 1 <= p <= 100: err.append(f"{w}: `points` must be a whole number from 1 to 100")
            if "countries" in c:
                _countries(c["countries"], w, err)
                if isinstance(c["countries"], list) and set(c["countries"]) - set(own): err.append(f"{w}: `countries` must be among the strategy's countries")
            covered |= set(c["countries"]) if isinstance(c.get("countries"), list) else set(own)
            if group:
                if not isinstance(c["all"], list) or len(c["all"]) < 2 or any(not isinstance(q, dict) for q in c["all"]): err.append(f"{w}: `all` must be a list of at least two tests"); continue
                for j, q in enumerate(c["all"], 1): err += [f"{w}, test {j}: unknown field {k!r}" for k in set(q) - {"variable", "op", "value"}]; _test(q, f"{w}, test {j}", err)
            else: _test(c, w, err)
        err += [f"{n}: no condition applies to {c}" for c in own if c in COUNTRIES and c not in covered]
    return err


def load(path=FILE) -> dict:
    """{name: strategy}; {} when the file is absent. A file with any problem stops the run: no rule is ever skipped silently."""
    path = Path(path)
    if not path.exists(): print(f"{path} not supplied yet: country-specific policy rules are NOT in the results"); return {}
    z = json.loads(path.read_text(encoding="utf-8")); err = check(z, set(pd.read_csv(ROOT / "qual/corpus.csv").doc_id))
    if err: raise SystemExit(f"{path}: {len(err)} problem(s)\n- " + "\n- ".join(err))
    return z["strategies"]


def rule_score(g, spec):
    """Points of every condition met, summed; ties go to the lower income bracket. Missing answers never meet a condition. Countries the
    strategy does not cover rank by income bracket only."""
    s, hit = pd.Series(0.0, g.index), lambda q: OPS[q["op"]](g[q["variable"]], q["value"]).fillna(False).astype(bool)
    for c in spec["conditions"]:
        m = pd.Series(True, g.index)
        for q in c.get("all", [c]): m &= hit(q)
        s += c.get("points", 1) * (m & g.country.isin(c.get("countries", spec["countries"]))).astype(float)
    return (s * 100 - g.income_bracket).where(g.country.isin(spec["countries"]), -g.income_bracket).to_numpy()


if __name__ == "__main__":
    S = load(sys.argv[1] if len(sys.argv) > 1 else FILE); print(f"OK: {len(S)} strategies" if S else "nothing to check"); [print(f"  {k}: {', '.join(v['countries'])}; {len(v['conditions'])} conditions") for k, v in S.items()]
