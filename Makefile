# v13 (reviewer round 1). `make v13` rebuilds every table and figure of the revision except the locked-test evaluation.
PY ?= python3 -W ignore
V  := scripts/v13
.PHONY: v13 tests audit thresholds validity main report shap income benchmarks generalisation bill rdm freeze dry-run final-test qual composition lift check-strategies policy v25

v13: tests audit thresholds validity main report shap income benchmarks generalisation bill rdm composition policy lift
tests: ; $(PY) -m pytest -q tests/test_v13_labels.py tests/test_v13_qual_and_models.py tests/test_v13_strategies.py
audit: ; $(PY) $(V)/01_data_audit.py
income: ; $(PY) $(V)/02_income_sensitivity.py
thresholds: ; $(PY) $(V)/03_thresholds.py
validity: ; $(PY) $(V)/04_validity.py
main: ; $(PY) $(V)/05_main_prediction.py --resume
report: ; $(PY) $(V)/05b_report.py
shap: ; $(PY) $(V)/06_shap.py
generalisation: ; $(PY) $(V)/07_generalisation.py
benchmarks: ; $(PY) $(V)/08_benchmarks.py
bill: ; $(PY) $(V)/09_bill_model.py
rdm: ; $(PY) $(V)/10_rdm.py
composition: ; $(PY) $(V)/13_composition_effect.py
# last step: lottery reference and lift, added to the finished tables
lift: ; $(PY) $(V)/14_lottery_lift.py
policy: ; $(PY) $(V)/15_policy_rules.py
check-strategies: ; $(PY) $(V)/strategies.py
qual: ; $(PY) qual/kappa.py
freeze: ; $(PY) $(V)/11_freeze.py
dry-run: ; $(PY) $(V)/12_final_test.py --dry-run
# one use only, after the freeze and a manual authorisation in config/final_selection_v13.json
final-test: ; $(PY) $(V)/12_final_test.py
# v25 additions: country table, headline metrics, energy-specific validity (new files only)
v25: ; $(PY) $(V)/19_country_table.py && $(PY) $(V)/20_headline_metrics.py && $(PY) $(V)/21_validity_energy.py
