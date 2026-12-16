"""Task 12, step 1: write config/final_selection_v13.json -- every choice fixed, with file hashes -- BEFORE the locked partition is read.
Configurations are chosen by the inner CV of models.Tuned on all development households. Authorisation is a separate, manual step."""
from common import *
from models import *
import hashlib, json, pickle, subprocess
from datetime import datetime, timezone
from importlib import import_module
M5 = import_module("05_main_prediction"); F = ROOT / "config/final_selection_v13.json"

if __name__ == "__main__":
    if F.exists() and json.loads(F.read_text()).get("test_accessed_at"): raise SystemExit("the locked partition was already scored under v13; the freeze cannot be rewritten")
    L, sel = pickle.load(open(CACHE / "labels.pkl", "rb")), []
    for r in [*RSPEC, "R2_50", "R3_50"]:
        a = M5.target_frame(L, r, "A"); y = a.hc.to_numpy(); s = (a.country + a.hc.astype(str)).to_numpy(); s = np.where(pd.Series(s).map(pd.Series(s).value_counts()) < 3, "rare", s)
        for m in MODELS:
            t = Tuned(m, a, y, feats(ORDER), SEED, s); sel.append({"threshold": r, "model": m, "config": t.cfg, "trees": t.trees}); print(sel[-1])
    sha = lambda p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest()
    old = json.loads((ROOT / "config/final_selection.json").read_text())
    F.write_text(json.dumps({"frozen_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "git_commit_at_freeze": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip(), "seed": SEED,
        "design": {"target": "A: high cost among low-income households (bracket <= 3)", "thresholds": "R0-R3: tau 0.80, one factor per country to 20% high cost; R2_50 and R3_50: need line at tau 0.50 (Hills), not rescaled; thresholds and factors learned on development households only", "features": "all six blocks", "models": sel, "probabilities": "Platt, inner 3-fold",
                   "decision": "cut-off = development prevalence", "targeting": "top 20% of low-income households within each country", "strategies": ["income", "scheme rule", "income+type*", "income+fuel*", "tree (depth 3)", "points"], "strategy_definitions": "scripts/v13/08_benchmarks.py", "country_policy_rules": "none: config/strategies.json was not supplied", "comparisons": "full CatBoost model minus each other model and strategy, paired bootstrap within country", "primary_metric": "AUROC; recall and precision at the 20% budget", "nothing_is_tuned_after": True},
        "sha256": {p: sha(p) for p in ("scripts/v13/common.py", "scripts/v13/models.py", "scripts/v13/05_main_prediction.py", "scripts/v13/08_benchmarks.py", "scripts/v13/12_final_test.py", "lib/identification/lines.py", "config/household_split_v1.csv")},
        "earlier_access_to_this_partition": {"at": old.get("test_accessed_at"), "what": "one evaluation of an earlier design (four countries, four-class models, different cost label); see AUDIT_AND_REPAIR_REPORT.md", "consequence": "the v13 evaluation is the SECOND look at these households, the first for this design and for Spain"},
        "test_unlock_authorized": False, "authorized_by": None, "test_accessed_at": None}, indent=1) + "\n"); print("written", F)
