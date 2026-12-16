# Changes in v13 (reviewer round 1)

All numbers below come from the named files in `outputs/v13/`. Unless a line says otherwise, they are cross-validated on the
development households (2,278 with income and cost, of which 1,221 low income). "Holm" = p-value corrected within its family of tests.

## 1. The locked test partition: this is a second look

**Earlier access.** The same 20% partition was scored once before, on 2026-09-20 (01:06 UTC), with an earlier design: four countries
(no Spain), four-class models and another cost label (`config/final_selection.json`, `AUDIT_AND_REPAIR_REPORT.md`). Those results
were in the README from that day. The v13 test scores must therefore be reported as a **second look**, not as an untouched test set.

**Was any v13 choice informed by that result?**

| v13 choice | Where it came from | Informed by the 2026-09-20 result? |
|---|---|---|
| Hyperparameter grid and chosen values | Grid written for v13; values chosen by inner cross-validation on development households | No |
| Strategies, as coded | Types of rule listed in the revision brief; weights, cut points and points learned on development households | No |
| Features and calibration | Six blocks of v12; Platt scaling inside training folds | No v13 selection was made on them |
| Thresholds R0-R3, tau 0.50 and 0.80, 20% matching, income cut-off, target A | Set in the revision brief, which gives substantive reasons for tau (Hills' median; matching R0/R1) and says "no selection on outcomes" | Nothing in the brief or the code refers to the result. **Only the authors can confirm this for choices made before v13** |

What was checked: no script in `scripts/v12/`, `scripts/v13/` or `lib/` reads the 2026-09-20 scores. `11_freeze.py` reads the old record
for its access date only. `common.load_dev()` loads only the train and validation households.

Two limits. The result was public in the README before v12 and the brief were written, so indirect influence cannot be ruled out from the
repository. And the assistant that wrote the v13 code had seen a short summary of the old result; it was not used for any choice above.

> **Authors to complete:** the choices fixed before v13 (the threshold family, income cut-off and blocks) and those set in the brief
> were / were not influenced by the 2026-09-20 result: ______

## 2. Results that change the paper's conclusions

The submitted manuscript is not in the repository. These are compared with the v12 design and with the figures quoted in the brief.

1. **No threshold is shown to be more valid than another.** Among low-income households, the adjusted hardship gap (high-cost minus
   other) is 0.042 (R0), 0.045 (R1), 0.085 (R2) and 0.059 (R3). R2 is the largest (95% CI 0.020 to 0.151) but not significant after
   Holm (p = 0.065). No difference between thresholds is significant, and none passes the equivalence test.
   **Write "cannot tell apart", not "no difference"** (`validity_verdicts.csv`).
2. **The study is too small to show equivalence within 5 points.** It can detect adjusted hardship gaps of roughly 7 to 10 points, and
   its chance of proving "no difference" is close to zero even if there is none (`validity_verdicts.csv`, `validity_power.csv`). For
   energy-bill aid, some tests do pass the margin of 5 points, but only about 4% of households get aid, so this says little.
3. **Climate adds nothing beyond region identity for classification.** Climate raises AUROC when added to income, but real climate never
   beats placebo climate after Holm (`block_tests.csv`, `block_gain_counts.csv`). In regions the model has not seen, the difference is
   between -0.013 and +0.013 (`leave_region_out_tests.csv`). The evidence is strong enough to claim equivalence (0.02) for only some
   thresholds and models.
4. **Climate does matter for the heating bill.** A 10% colder region has a heating bill about 12.5 to 13% higher (elasticity 1.24 to
   1.30 in models A-E, df about 124, p < 0.001); controls for fuel and dwelling do not remove it. Climate explains 16 to 18% of
   the regional variance (`bill_model.csv`).
5. **Need-line energy poverty is hard to predict.** On the main target, CatBoost AUROC is 0.80 (R0), 0.74 (R1), 0.62 (R2), 0.64 (R3) and
   0.65 (need line at tau 0.50). The logit carries little signal for matched need lines (0.54 to 0.55) (`main_metrics.csv`). Part of
   the good R0/R1 score is built in: the dwelling drives spending, which defines the label (`mechanical_checks.csv`).
6. **The household block adds no significant gain over income on the main target** (0 of 12 tests) (`block_gain_counts.csv`).
7. **The full model beats simple rules, but misses many households.** Helping 20% of low-income households, it reaches 49% (R0), 41% (R1),
   30% (R2) and 33% (R3) of the energy poor. It beats every rule after Holm except income + fuel under R2 (+5.8 points, p = 0.07). The
   scheme rule (income + household type) does about as well as a lottery (`benchmarks.csv`, `benchmark_tests.csv`).
8. **The model does not serve all groups equally.** Under R0 it misses 62% of energy-poor urban households but 37% of rural ones
   (`fairness.csv`).
9. **The model travels unevenly.** Trained on four countries and tested on the fifth, R0 AUROC is 0.82 in Poland, 0.66 in Hungary and
   0.63 in Bulgaria; need-line AUROC is 0.47 to 0.58, close to chance (`leave_country_out.csv`). Pooled and country-only training do not
   differ significantly after Holm (`pooled_vs_country.csv`).
10. **There is no stable "best combination" of blocks.** The nested search picks 4 to 8 different sets over 15 folds, and the chosen
    set never does significantly better than all blocks (`selection_stability.csv`).
11. **Country results cannot be reported everywhere.** With fewer than 30 positives they are suppressed: Spain under R0-R3, and
    Italy under R0, R2 and R3.
12. **The income definition changes how many households count as LIHC, not the main result.** The share is 9 to 13% with bracket <= 3 and
    4 to 9% with the two alternatives. The full CatBoost model beats income alone under all three (Holm p <= 0.031); the logit does not
    for the need lines (`income_sensitivity.csv`).
13. **Overfitting is smaller but not gone.** Training balanced accuracy is now about 0.6 to 0.84, against 0.52 to 0.73 in
    cross-validation (`overfitting.csv`).

## 2b. Locked test partition: second-look results

Frozen 2026-12-16 17:43 UTC, scored once at 17:50 UTC. 296 low-income households. 95% intervals from a household bootstrap within
country. CatBoost, all six blocks; "CV" is the cross-validated value on development households. Source: `final_test.csv`.

| Threshold | Positives | AUROC, test (95% CI) | AUROC, CV | Reached at 20% budget, test (95% CI) | Reached, CV |
|---|---|---|---|---|---|
| R0 fixed spending | 55 | 0.828 (0.762-0.884) | 0.799 | 55% (42-67) | 49% |
| R1 energy burden | 79 | 0.783 (0.723-0.838) | 0.744 | 44% (33-56) | 41% |
| R2 need line | 52 | 0.697 (0.610-0.782) | 0.624 | 40% (27-54) | 30% |
| R3 need line + climate | 51 | 0.740 (0.660-0.808) | 0.640 | 45% (32-59) | 33% |
| R2 at tau 0.50 | 138 | 0.694 (0.635-0.753) | 0.649 | 30% (23-38) | 27% |
| R3 at tau 0.50 | 141 | 0.733 (0.677-0.786) | 0.623 | 33% (25-40) | 26% |

* **No drop on the test households.** CatBoost scores are above the cross-validated ones under all six thresholds. For the two
  lines with climate, the test interval lies wholly above the CV value.
* **Do not read this as better performance.** It is one sample of 296 households, shared by all six rows. Two design differences may
  also help, but were not tested: the final models train on more households than each CV fold, and need lines are cross-fitted in
  development but fitted once for the test. The cross-validated results remain the main ones.
* **The ranking holds:** R0 and R1 are easier to predict than the need lines at matched prevalence.
* **The full model beats every simple rule on AUROC** (all intervals above zero). For households reached, the interval includes zero
  against income + fuel under R2 and R3, and against the points score under R2 at tau 0.50. These intervals are not corrected for
  multiple comparisons.
* **CatBoost and XGBoost cannot be told apart** on the test households under any threshold (AUROC).
* The test does not include the climate placebo, the validity checks or single blocks, so it neither confirms nor changes those results.
  Country results are not reported.

## 3. Data corrections and clarifications

* **Polish household composition.** In the raw file, Poland stores the six age-by-gender counts in another order than the codebook. Read
  as in the codebook, it looked as if Polish households had many more children and older people (mean children 1.32, now 0.61; aged
  65 and over 1.26, now 0.48). v13 corrects this (`s1_order_check.csv`, `poland_composition_variables.csv`).
* **Other countries.** Bulgaria, Hungary and Spain match the codebook. In Italy the age columns are in the right order but gender is
  unreliable; v13 uses no gender variable.
* **Need lines use only total household size** among the composition variables. It is identical before and after the correction, so no
  label changes (`need_line_inputs.csv`).
* **Effect on Poland's household-block results.** Small: no change is significant after Holm. The largest falls in AUROC are 0.052 (R0,
  XGBoost, p = 0.064) and 0.037 (need line + climate at tau 0.50, p = 0.055) (`poland_household_block.csv`).
* **Income brackets.** The weighted share in brackets 1-3 is 72.5% in Hungary and 81.5% in Poland. The workbook only names them "Bracket 1"
  to "Bracket 10", so they are not true deciles, and the file does not explain the high shares.
* **Cold homes** were asked only in Hungary and Spain (512 low-income households, 53 cold homes). This check is now supplementary
  (`supplementary/`).
* **The six non-study countries** were never loaded by the v12 scripts (`training_sample_check.csv`).

## 4. Reviewer points

| Point | Topic | Script (`scripts/v13/`) | Output |
|---|---|---|---|
| 1.1 | Main target: high cost among low-income households | `05_main_prediction`, `05b_report` | `main_metrics`, `block_tests`, `block_gain_counts`, `mechanical_checks`, `shapley_blocks` |
| 1.2, 1.3 | Matched prevalence, tau curve, need-line coefficients | `03_thresholds` | `matched_calibration`, `tau_curve`, `qr_coefficients`, `fig_tau_curve` |
| 1.4 | Validity, equivalence, power, hidden energy poverty | `04_validity` | `validity`, `validity_paired`, `validity_power`, `validity_verdicts`, `supplementary/*` |
| 1.5 | Sample flow, missing data, weights, regions, income definitions | `01_data_audit`, `02_income_sensitivity`, `13_composition_effect` | `sample_flow`, `missingness`, `weights`, `regions*`, `income_brackets`, `income_sensitivity`, `s1_order_check`, `poland_*` |
| 2.1, 2.7 | Unseen regions and countries, training sample, selection stability | `07_generalisation` | `leave_region_out*`, `leave_country_out`, `pooled_vs_country`, `selection_*`, `training_sample_check` |
| 2.2, 2.3, 2.4, 2.6 | Tuning, calibration, corrected tests, small cells, SHAP | `models`, `05b_report`, `06_shap` | `hyperparameter*`, `overfitting`, `calibration`, `reliability_curves`, `fig_reliability`, `shap_blocks`, `region_climate_collinearity` |
| 2.8 | Simple rules, leakage, fairness | `08_benchmarks` | `benchmarks`, `benchmark_tests`, `fairness`, `scorecard_rules.txt`, `fig_benchmarks` |
| 2.10 | Climate and bill model | `09_bill_model` | `bill_model`, `bill_model_coefficients`, `region_test` |
| Added | Robust decision making | `10_rdm` | `rdm_*`, `fig_rdm` |
| Added | Qualitative strand | `qual/` | corpus, codebook, coding sheet, `kappa.py` |
| Task 12 | Locked test, second look | `11_freeze`, `12_final_test` | `config/final_selection_v13.json`, `final_test` |

## 5. Still open

* `config/strategies.json` (country rules from the policy documents) was not supplied, so these rules are in neither the robust decision
  results nor the test evaluation.
* The robust decision scenarios are stylised and exploratory, not forecasts. The all-blocks logit has the lowest regret there, but it
  is retrained in every scenario while CatBoost and the tree stay fixed, so the comparison favours it.
* Corpus entries BG03 and IT03 are incomplete, and the coder columns are empty.
