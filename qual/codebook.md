# Codebook: national energy-poverty policy documents

**Unit of coding:** one excerpt (a sentence or a paragraph that makes one point).
**Procedure:** two coders code every excerpt independently. For each excerpt x code, write 1 (applies) or 0 (does not apply). Several codes can apply to one excerpt. Do not discuss codes before both columns are complete. Agreement: `python qual/kappa.py`.

The *illustrations* below are invented to show the boundary of a code. They are not quotations and must not be cited.

| Code | Definition | Include | Do not include | Illustration (invented) |
|---|---|---|---|---|
| `B_INCOME` | Information on income or means is used or called for | Income limits, means tests, benefit status | Energy prices | "Households below the income limit may apply." |
| `B_HOUSEHOLD` | Household composition, age, health or disability | Children, pensioners, single parents, disability | Income of members (use `B_INCOME`) | "Priority for families with three or more children." |
| `B_DWELLING` | Size, type, age or efficiency of the dwelling | Floor area, energy certificate, insulation | Heating equipment | "Homes in class F or G." |
| `B_HEATING` | Heating system or fuel | Solid fuel, district heating, boiler type | Insulation | "Households heating with coal." |
| `B_REGION` | Place: region, municipality, rural or urban | Regional quotas, rural supplements | Climate zones (use `B_CLIMATE`) | "Higher amounts in rural municipalities." |
| `B_CLIMATE` | Climate, weather or climate zone | Degree days, climate zones, heat waves | Climate-change mitigation aims | "The amount rises with the climate zone." |
| `THRESHOLD` | How high energy cost or energy poverty is defined | Share of income, required cost, M/2, 2M | Income limits for eligibility (use `ELIGIBILITY`) | "Energy cost above twice the median share." |
| `ELIGIBILITY` | A rule that decides who receives support | Conditions, categories, application rules | General statements on vulnerable groups | "Recipients of social assistance qualify automatically." |
| `MONITORING` | An indicator used to measure energy poverty or a programme | Arrears, inability to keep warm, number reached | Targets with no indicator | "The share of households with arrears is reported yearly." |
| `SUPPORT_SIZE` | How the amount of support is set | Flat amounts, amounts by household size or zone, percentages | Total programme budget | "Two or more persons receive a higher amount." |

**Link to the model:** the six `B_` codes match the information blocks of the quantitative part (income, household, dwelling, heating system and fuel, region, climate). Excerpts with `ELIGIBILITY` are the source for `config/strategies.json` (format: `qual/strategies_schema.md`, example: `qual/strategies_template.json`).
