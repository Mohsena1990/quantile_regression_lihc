# Format of `config/strategies.json`

Written for: the team members who turn the coded policy documents into rules. Checked by `make check-strategies`; examples in
`qual/strategies_template.json`. Any error stops the run and is listed, so no rule is skipped silently.

## Top level

| Field | Required | Value |
|---|---|---|
| `strategies` | yes | Object: strategy name -> strategy. Names must be unique and differ from the eight built-in ones |
| `version`, `note` | no | Free text |

## Strategy

| Field | Required | Value |
|---|---|---|
| `countries` | yes | List from `Bulgaria`, `Hungary`, `Italy`, `Poland`, `Spain` |
| `source_doc_id` | yes | One `doc_id` from `qual/corpus.csv`, or a list of them |
| `source_excerpt_id` | yes | Excerpt number(s) in the coding sheet, as text or a list of texts |
| `conditions` | yes | List of one or more conditions; every country listed needs at least one |
| `note` | no | Free text, e.g. what could not be coded |

## Condition

| Field | Required | Value |
|---|---|---|
| `variable`, `op`, `value` | yes, unless `all` is used | One test, see below |
| `all` | instead of the three above | List of two or more tests that must **all** be true (AND) |
| `points` | no, default 1 | Whole number 1 to 100 |
| `countries` | no | Limits the condition to some of the strategy's countries |
| `note` | no | Free text |

| `op` | Meaning | `value` |
|---|---|---|
| `<=`, `>=` | at most, at least | one number |
| `==` | equal to | one value |
| `in` | one of | a list |

## Variables

| Variable | Allowed values |
|---|---|
| `income_bracket` | 1 to 10 |
| `income_eur_total`, `income_eur_equiv` | EUR per year, household / per equivalent adult. **Estimated from the bracket**, so a euro limit is only approximate |
| `household_size`, `children_count`, `elderly_count` (65+), `respondent_age` | number, 0 or more |
| `pensioner_hh` (someone aged 65+), `children_hh`, `single_parent`, `rural` (area type 4-5) | 0 or 1 |
| `employment_status` (respondent) | 1 full-time, 2 part-time, 3 unemployed over 3 months, 4 retired, 5 student, 6 other inactive. Only `==`, `in` |
| `area_type` | 1 big city, 2 suburbs, 3 town or small city, 4 village, 5 countryside |
| `region` | NUTS2 code, e.g. `ES61`. Only `==`, `in` |
| `primary_heating_fuel` | `electricity`, `district_heating`, `gas_lpg`, `wood`, `coal_coke`, `pellets`, `fuel_oil`, `waste`, `biomass`, `heat_pump`, `other`. Only `==`, `in` |
| `H1` dwelling type | 1 detached, 2 attached house, 3 flat in building of 2-5, 4 flat in building of 6+. Only `==`, `in` |
| `H2` year built | 1 before 1950, 2 1950s, 3 1960s, 4 1970s, 5 1980s, 6 1990s, 7 2000-2009, 8 2010-2016 |
| `H3` floor area | 1 up to 42 m2, 2 43-65, 3 66-90, 4 91-120, 5 120-200, 6 over 200 |
| `insulation_count` (insulation measures) | 0 to 3 |
| `hdd_normal` (long-term heating degree days) | number, 0 or more |

## How a strategy is scored

1. Only low-income households compete, within their own country, for the budget.
2. A household gets the points of every condition it meets, and the points are added. Two separate conditions therefore work as
   "either", with those who meet both ranked higher.
3. The highest totals are helped first. Ties go to the lower income bracket, then are shared equally.
4. A missing answer never meets a condition.
5. Countries not in `countries` are ranked by income bracket only. The result is pooled over all five countries, so a rule for one
   country mostly measures "income only". **To compare national rules, put them in one strategy** that lists all five countries and give each
   condition its own `countries`.

## What cannot be coded

* **Not in the survey:** disability, receipt of social assistance, energy certificate. Write them in `note`; do not use a substitute
  without saying so there.
* **Energy cost or energy share of income** (10% rule, 2M, M/2). They define who counts as energy poor, so using them to select
  households would be circular. Keep these excerpts under `THRESHOLD`.
* **Receipt of energy-bill aid (S7).** It is one of the validity checks.
