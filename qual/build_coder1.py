"""Coder 1 (first author's assistant) output for the policy-document analysis: corpus, coded excerpts and strategies.

Run:  python qual/build_coder1.py
Writes qual/corpus.csv, qual/excerpts.csv, qual/coding_sheet.xlsx (coder_1 filled, coder_2 empty) and config/strategies.json.

Every excerpt below was read in the source named in `doc_id` (accessed 16 December 2026). Quotations are kept short; the English
text is a faithful translation of the provision, the original-language wording is in `original` where it was available. Where a
primary text could not be retrieved, the excerpt comes from an official or academic secondary source and `source_level` says so.
"""
from __future__ import annotations
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ACCESSED = "2026-12-16"
CODES = ["B_INCOME", "B_HOUSEHOLD", "B_DWELLING", "B_HEATING", "B_REGION", "B_CLIMATE", "THRESHOLD", "ELIGIBILITY", "MONITORING",
         "SUPPORT_SIZE"]

# ---------------------------------------------------------------------------------------------------------------------------
# Corpus. Search strategy: for each of the five countries, (1) the statutory definition or official indicator of energy poverty,
# (2) the legal eligibility rule of each national energy-support scheme in force in 2025-2026, (3) the Social Climate Plan (final
# or latest public draft) on how vulnerable households are identified. Sources: official journals and legal databases, ministry
# and regulator websites, the Commission's Energy Poverty Advisory Hub country fiches; academic or NGO sources only where the
# primary text could not be retrieved. Inclusion: the document states who is energy poor or who is eligible for support.
# Exclusion: transport poverty, business support, budget-only documents.
# ---------------------------------------------------------------------------------------------------------------------------
CORPUS = [
    # id, document, country, type, date, url, inclusion_reason, source_level, status
    ("EU02", "Regulation (EU) 2023/955 establishing a Social Climate Fund (consolidated 2024-06-30)", "EU", "Regulation", "2023-05-10",
     "https://eur-lex.europa.eu/eli/reg/2023/955/2024-06-30/eng/pdf", "Definition of vulnerable households and plan content",
     "primary", "read and coded"),
    ("BG03", "Ordinance on the criteria, conditions and procedure for determining the status of households in energy poverty and of "
     "vulnerable electricity customers (text submitted to the Council of Ministers, Oct 2023; adopted by Decree No 267/2023)",
     "Bulgaria", "Ordinance", "2023-10",
     "https://www.me.government.bg/uploads/manager/source/VOP/obshtestveno obsajdane/EBednost/Naredba_EBednost_MS_10.2023.pdf",
     "Statutory criteria for households in energy poverty", "primary (pre-adoption text)", "read and coded"),
    ("BG02", "EPAH country fiche Bulgaria (March 2026)", "Bulgaria", "Country fiche", "2026-03",
     "https://energy-poverty.ec.europa.eu/sites/default/files/country_fiches/EPAH-Countryfiche_Bulgaria.pdf",
     "Confirms adoption as Decree No 267 (2023) and the three criteria", "secondary (Commission)", "read; corroborates BG03"),
    ("BG04", "Ordinance No RD-07-5 of 16.05.2008 on targeted heating aid, as described in Shopov (2016), Economic Thought 6",
     "Bulgaria", "Ordinance (secondary description)", "2016",
     "https://www.iki.bas.bg/Journals/EconomicThought/2016/2016-6/4_shopov_en.pdf",
     "Eligibility of the national heating allowance", "secondary (academic); consolidated primary text not retrievable",
     "read and coded"),
    ("BG05", "Draft Social Climate Plan of Bulgaria (public consultation, June 2025), as assessed by REScoop.eu", "Bulgaria",
     "Social Climate Plan draft (secondary assessment)", "2025-06",
     "https://www.rescoop.eu/policy/financing-tracker/social-climate-fund/bulgaria-socialclimatefund",
     "How the plan identifies vulnerable households", "secondary (NGO); primary on strategy.bg consultation 9209",
     "read and coded"),
    ("HU03", "Government Decree 259/2022 (VII.21.) on universal-service tariffs (regulated price up to average consumption)",
     "Hungary", "Government decree", "2022-07-21", "https://njt.jog.gov.hu/jogszabaly/2022-259-20-22",
     "Rule that sets who pays the regulated price", "primary (+ official supplier notices for the volumes)", "read and coded"),
    ("HU04", "Government Decree 290/2022 (VIII.5.) on the gas price discount for large families", "Hungary", "Government decree",
     "2022-08-05", "https://njt.jog.gov.hu/jogszabaly/2022-290-20-22", "Household-type rule for regulated gas volume",
     "primary (+ MVM Next information sheet for volumes)", "read and coded"),
    ("HU05", "Social fuel programme for municipalities (Ministry of Interior call; municipal decrees 2025); REKK policy brief 2026/02",
     "Hungary", "Programme rules (municipal decrees + policy brief)", "2025-2026",
     "https://rekk.hu/downloads/academic_publications/rekk_policybrief_hu_2026_02.pdf",
     "Only targeted heating support in Hungary", "primary municipal decrees on njt.jog.gov.hu + secondary (REKK)", "read and coded"),
    ("HU02", "EPAH country fiche Hungary (March 2026)", "Hungary", "Country fiche", "2026-03",
     "https://energy-poverty.ec.europa.eu/sites/default/files/country_fiches/EPAH-Countryfiche_Hungary.pdf",
     "NECP concept of energy poverty and size estimate", "secondary (Commission)", "read and coded"),
    ("IT01", "ARERA press release: ISEE threshold for the social bonuses raised to EUR 9,796 (23 January 2026); Resolution 2/2026/R/com",
     "Italy", "Regulator notice", "2026-01-23", "https://www.arera.it/fileadmin/allegati/com_stampa/26/cs_agg_ISEE_Bonus_sociali.pdf",
     "Eligibility rule of the electricity and gas social bonus", "primary", "read and coded"),
    ("IT03", "PNIEC (2020 and 2023/2024 updates): energy-poverty definition, indicator and target, as documented by Istat and "
     "Banca d'Italia (QEF 1083, 2026); final PNIEC June 2024 at mase.gov.it (section 2.4.4)", "Italy", "NECP (via official "
     "statistical paper)", "2024-06",
     "https://www.bancaditalia.it/pubblicazioni/qef/2026-1083/QEF_1083_26.pdf", "National measure and monitoring of energy poverty",
     "secondary (Banca d'Italia/Istat); PNIEC PDF https://mase.gov.it/sites/default/files/PNIEC_2024_revfin_01072024 errata corrige "
     "pulito.pdf could not be retrieved", "read and coded"),
    ("PL01", "Energy Law (Prawo energetyczne), art. 5gb: energy poverty (Dz.U. 2026 poz. 43, consolidated)", "Poland", "Statute",
     "2026", "https://arslege.pl/prawo-energetyczne/k257/a135812/", "Statutory definition of energy poverty",
     "primary text on a legal portal (cite ISAP)", "read and coded"),
    ("PL02", "Ministry of Energy: stronger protection of energy consumers (act of 13 March 2026)", "Poland", "Government page",
     "2026-05-15", "https://www.gov.pl/web/energia/wieksza-ochrona-odbiorcow-energii",
     "Building-efficiency criterion added in 2026", "primary (official)", "read and coded"),
    ("PL03", "Energy Law, art. 5c (energy allowance) and art. 3 pt 13c (vulnerable electricity customer = housing-allowance recipient)",
     "Poland", "Statute", "2026", "https://lexlege.pl/prawo-energetyczne/art-5c/", "Eligibility of the energy allowance",
     "primary text on a legal portal (+ municipal guidance samorzad.gov.pl)", "read and coded"),
    ("PL04", "Act on the heating voucher (bon ciepłowniczy), Dz.U. 2025 poz. 1302; gov.pl application page", "Poland", "Statute",
     "2025", "https://eli.gov.pl/api/acts/DU/2025/1302/text/T/D20251302L.pdf", "Eligibility of the district-heating voucher",
     "primary", "read and coded"),
    ("PL05", "Draft Social Climate Plan of Poland (version of 4 June 2025), as reported by the Ministry of Climate (PAP)", "Poland",
     "Social Climate Plan draft (secondary report)", "2025-06-04", "https://xyz.pl/dzieje-sie/polska-nie-zdazy-z-przygotowaniem-planu-spoleczno-klimatycznego-w-terminie-4115",
     "Indicator used in the plan", "secondary (press report of ministry statement)", "read and coded"),
    ("ES04", "Real Decreto 897/2017 (consolidated), art. 3: definition of the vulnerable consumer; MITECO FAQ on the bono social",
     "Spain", "Royal decree", "2017-10-06", "https://www.miteco.gob.es/va/energia/pobreza-energetica/pe-001/preguntas-frecuentes-bono-social.html",
     "Eligibility of the electricity social bonus", "primary (official ministry rendering; BOE-A-2017-11505)", "read and coded"),
    ("ES05", "Real Decreto-ley 15/2018, arts. 5-9: bono social térmico", "Spain", "Royal decree-law", "2018-10-05",
     "https://www.bocm.es/boletin/CM_Orden_BOCM/2024/04/16/BOCM-20240416-21.PDF", "Eligibility and amount of the thermal social bonus",
     "primary (as recited in an official regional order)", "read and coded"),
    ("ES06", "Proyecto de Plan Social para el Clima (public information, 25 May 2026)", "Spain", "Social Climate Plan draft",
     "2026-05-25", "https://www.miteco.gob.es/es/energia/estrategia-normativa/plan-social-para-el-clima--pspc-.html",
     "How the plan targets vulnerable households", "primary (official summary page)", "read and coded"),
]

# ---------------------------------------------------------------------------------------------------------------------------
# Excerpts (coder 1). codes = set of codes that apply.
# ---------------------------------------------------------------------------------------------------------------------------
EX = [
    ("E01", "EU02", "Art. 2(10)", "Vulnerable households: households in energy poverty or households, including low-income and lower "
     "middle-income ones, that are significantly affected by the price impacts of emissions trading for buildings and lack the means "
     "to renovate the building they occupy.", "", {"B_INCOME", "B_DWELLING", "B_HEATING", "ELIGIBILITY"}),
    ("E02", "BG03", "Art. 3(1)", "A household in energy poverty is determined on the basis of: (1) the disposable average monthly "
     "income of household members; (2) the cost of typical energy consumption; (3) the energy characteristics of the dwelling.",
     "Домакинство в положение на енергийна бедност се определя въз основа на: ...", {"B_INCOME", "B_DWELLING", "THRESHOLD",
                                                                                    "ELIGIBILITY"}),
    ("E03", "BG03", "Art. 5(1)", "Disposable income per person is household disposable income minus the typical energy cost, divided "
     "by the number of household members and by 12; the household is energy poor if this is at or below the official poverty line.",
     "", {"B_INCOME", "B_HOUSEHOLD", "THRESHOLD"}),
    ("E04", "BG03", "Art. 6(4)-(5)", "The typical floor area rises with household size from 40 m2 (one person) to 90 m2 (six persons); "
     "a vulnerability coefficient of 1.3 applies to households with persons over 65, persons with a disability above 50% or children "
     "under 18.", "", {"B_HOUSEHOLD", "B_DWELLING", "THRESHOLD"}),
    ("E05", "BG03", "Art. 3(2)", "A vulnerable electricity customer is a household customer who is over 65 and lives alone or with "
     "other persons over 65, or has a permanent disability of 50% or more, in both cases with income after energy costs at or below "
     "the poverty line; or needs electricity-dependent medical devices; or received monthly social assistance or targeted heating aid "
     "in the previous heating season.", "Уязвим клиент за снабдяване с електрическа енергия е битов клиент ...",
     {"B_INCOME", "B_HOUSEHOLD", "ELIGIBILITY"}),
    ("E06", "BG04", "Ordinance RD-07-5, definition of DMIH", "The differentiated minimum income for heating is an individual threshold "
     "based on the person's age, marital status and health; the applicant's income must be below it.", "",
     {"B_INCOME", "B_HOUSEHOLD", "ELIGIBILITY"}),
    ("E07", "BG04", "Coefficients 2014-2016", "Thresholds are a percentage of the guaranteed minimum income, highest for persons over "
     "75 living alone (311.08%), persons over 65 living alone (297.88%), single parents with a child (272.68%) and persons living "
     "alone with a disability (272.68%), lower for spouses (167.08%) and children (180.28%).", "",
     {"B_INCOME", "B_HOUSEHOLD", "ELIGIBILITY"}),
    ("E08", "BG04", "Amount and use", "The allowance equals a standard of 385 kWh times the average household electricity price; "
     "beneficiaries may use it for district heating, electricity, solid fuel or natural gas.", "", {"B_HEATING", "SUPPORT_SIZE"}),
    ("E09", "BG05", "Definition", "The plan's definition of energy poverty is consistent with the Energy Act and includes two criteria: "
     "income below the official poverty line after deducting energy costs, and use of certain fuels (coal, gas, liquid fuels) that "
     "will be affected by ETS2.", "", {"B_INCOME", "B_HEATING", "THRESHOLD", "ELIGIBILITY"}),
    ("E10", "BG05", "Wood users", "Direct financial support is also envisaged for households that heat with wood, although they are "
     "not covered by ETS2.", "", {"B_HEATING", "ELIGIBILITY"}),
    ("E11", "HU03", "Sec. 2", "From 1 August 2022 residential customers pay the regulated price up to 2,523 kWh of electricity and "
     "1,729 m3 of gas per metering point and year (average consumption); consumption above this is billed at a higher price.",
     "átlagfogyasztásig rezsicsökkentett díj", {"B_HEATING", "ELIGIBILITY", "SUPPORT_SIZE"}),
    ("E12", "HU04", "Sec. 2(1)", "For families with three children the regulated-price gas volume rises to 2,329 m3, and by a further "
     "300 m3 for each additional child.", "", {"B_HOUSEHOLD", "B_HEATING", "ELIGIBILITY", "SUPPORT_SIZE"}),
    ("E13", "HU05", "Programme rules", "The social fuel support can be used only in settlements of no more than 5,000 inhabitants; the "
     "municipality sets the rules of social need in a local decree and gives firewood or brown coal in kind.",
     "csak az 5000 főnél nem nagyobb településeken", {"B_INCOME", "B_HEATING", "B_REGION", "ELIGIBILITY"}),
    ("E14", "HU02", "National definition", "The National Energy and Climate Plan (2024) introduces the concept of energy poverty; around "
     "300,000 people may be energy poor (3% of the population), and it highlights the role of the energy price-cap system.", "",
     {"MONITORING"}),
    ("E15", "IT01", "Press release", "From 1 January 2026 the ISEE threshold for receiving the social bonuses automatically rises from "
     "EUR 9,530 to EUR 9,796; it remains EUR 20,000 for households with at least four dependent children.",
     "soglia minima per ottenere automaticamente i bonus passa dagli attuali 9.530 euro a 9.796 euro, resta invariata a 20.000 euro "
     "quella per i nuclei familiari con almeno 4 figli a carico", {"B_INCOME", "B_HOUSEHOLD", "ELIGIBILITY"}),
    ("E16", "IT03", "PNIEC 2020 indicator", "A household is energy poor if its energy share of spending is more than double the average "
     "share and its total spending net of energy is below the relative poverty line, or if its equivalent spending is below the median "
     "and its heating spending is zero; target: 7-8% of households by 2030.", "superiore al doppio della quota media",
     {"B_INCOME", "THRESHOLD", "MONITORING"}),
    ("E17", "IT03", "PNIEC 2023 update", "Pending a national definition, monitoring uses the share of the population unable to keep the "
     "home adequately warm, chosen for comparability with other Member States.", "", {"MONITORING"}),
    ("E18", "PL01", "Art. 5gb(1)", "Energy poverty is a situation in which a household has low income, bears high energy expenditure "
     "and lives in a dwelling or building of low energy efficiency.", "1) osiąga niskie dochody; 2) ponosi wysokie wydatki na cele "
     "energetyczne; 3) zamieszkuje w lokalu lub budynku o niskiej efektywności energetycznej", {"B_INCOME", "B_DWELLING", "THRESHOLD"}),
    ("E19", "PL01", "Art. 5gb(3)", "Low income means monthly income not above 75% of the minimum wage for a one-person household (with "
     "per-person limits for larger households).", "75 % minimalnego wynagrodzenia za pracę – w przypadku gospodarstwa 1-osobowego",
     {"B_INCOME", "B_HOUSEHOLD", "THRESHOLD"}),
    ("E20", "PL02", "2026 amendment", "A low-efficiency dwelling is one in the 43% of buildings with the worst energy performance; for "
     "2026, 142 kWh/(m2 year) for multi-family and 163.5 kWh/(m2 year) for single-family buildings.", "",
     {"B_DWELLING", "THRESHOLD"}),
    ("E21", "PL03", "Art. 5c and art. 3 pt 13c", "The flat-rate energy allowance is paid to the vulnerable electricity customer, i.e. a "
     "person who has been granted the housing allowance.", "Odbiorcy wrażliwemu energii elektrycznej przysługuje zryczałtowany dodatek "
     "energetyczny", {"B_INCOME", "ELIGIBILITY"}),
    ("E22", "PL04", "Art. 2", "The heating voucher is paid to households with monthly income up to PLN 3,272.69 (one person) or "
     "PLN 2,454.52 per person (several persons) that receive heat from a district-heating system at a price above PLN 170/GJ net.", "",
     {"B_INCOME", "B_HOUSEHOLD", "B_HEATING", "ELIGIBILITY"}),
    ("E23", "PL04", "Amounts", "The voucher is PLN 500, 1,000 or 1,750 (2025) and PLN 1,000-3,500 (2026), depending on the local "
     "district-heating price band.", "", {"B_HEATING", "SUPPORT_SIZE"}),
    ("E24", "PL05", "Draft plan", "A household can be considered energy poor if it meets two criteria at once: low income and high "
     "hypothetical energy expenditure; energy poverty affects 12% of the population.", "", {"B_INCOME", "THRESHOLD", "MONITORING"}),
    ("E25", "ES04", "Art. 3", "The holder's income must be at or below 1.5 times IPREM (14 payments) for a person living alone; the "
     "multiplier rises by 0.3 for each additional adult and by 0.5 for each minor.", "", {"B_INCOME", "B_HOUSEHOLD", "ELIGIBILITY"}),
    ("E26", "ES04", "Art. 3", "Holders of a large-family title qualify without verification of income; pensioners receiving the minimum "
     "pension qualify, as do households where a member receives the Ingreso Mínimo Vital.", "", {"B_INCOME", "B_HOUSEHOLD",
                                                                                            "ELIGIBILITY"}),
    ("E27", "ES05", "Arts. 5, 8, 9", "Beneficiaries of the thermal social bonus are the beneficiaries of the electricity social bonus at "
     "31 December of the previous year; the amount depends on the degree of vulnerability and the climate zone of the dwelling.", "",
     {"B_CLIMATE", "ELIGIBILITY", "SUPPORT_SIZE"}),
    ("E28", "ES06", "Measures M1-M3", "Measures target the rehabilitation of vulnerable neighbourhoods, residential buildings with "
     "vulnerable residents and individual dwellings of vulnerable households, with special attention to rural, remote and "
     "disadvantaged urban areas.", "", {"B_DWELLING", "B_REGION", "ELIGIBILITY"}),
]

# ---------------------------------------------------------------------------------------------------------------------------
# Strategies: eligibility rules coded into survey variables (income brackets are national deciles; mapping is approximate).
# ---------------------------------------------------------------------------------------------------------------------------
def t(variable, op, value):
    return {"variable": variable, "op": op, "value": value}


ETS2_FUELS = ["coal_coke", "gas_lpg", "fuel_oil"]
SCHEMES = [
    # Bulgaria: heating aid (lowest income, higher thresholds for the elderly living alone and single parents)
    {"countries": ["Bulgaria"], "points": 2, **t("income_bracket", "<=", 1)},
    {"countries": ["Bulgaria"], "points": 2, "all": [t("income_bracket", "<=", 2), t("household_size", "==", 1), t("elderly_count", ">=", 1)]},
    {"countries": ["Bulgaria"], "points": 2, "all": [t("income_bracket", "<=", 2), t("single_parent", "==", 1)]},
    # Hungary: regulated prices are universal (not codable as targeting); targeted parts: social fuel in small settlements,
    # large-family gas volume
    {"countries": ["Hungary"], "points": 2, "all": [t("rural", "==", 1), t("income_bracket", "<=", 3),
                                                    t("primary_heating_fuel", "in", ["wood", "coal_coke"])]},
    {"countries": ["Hungary"], "points": 1, "all": [t("children_count", ">=", 3), t("primary_heating_fuel", "==", "gas_lpg")]},
    # Italy: social bonus (ISEE <= 9,796 EUR ~ lowest two deciles; <= 20,000 EUR with 4+ children ~ below the median)
    {"countries": ["Italy"], "points": 2, **t("income_bracket", "<=", 2)},
    {"countries": ["Italy"], "points": 2, "all": [t("children_count", ">=", 4), t("income_bracket", "<=", 5)]},
    # Poland: energy allowance via housing allowance (income and floor-area limits); heating voucher for district heating
    {"countries": ["Poland"], "points": 2, "all": [t("income_bracket", "<=", 3), t("H3", "<=", 3)]},
    {"countries": ["Poland"], "points": 1, "all": [t("income_bracket", "<=", 4), t("primary_heating_fuel", "==", "district_heating")]},
    # Spain: bono social (income <= 1.5 IPREM scaled by members ~ lowest three deciles; large families; low-income 65+)
    {"countries": ["Spain"], "points": 2, **t("income_bracket", "<=", 3)},
    {"countries": ["Spain"], "points": 2, **t("children_count", ">=", 3)},
    {"countries": ["Spain"], "points": 2, "all": [t("pensioner_hh", "==", 1), t("income_bracket", "<=", 2)]},
]
DEFINITIONS = [
    # Bulgaria: statutory criteria (income after typical cost <= poverty line; higher typical cost for 65+, children, poor dwellings)
    # and the draft Social Climate Plan (ETS2 fuels; wood users)
    {"countries": ["Bulgaria"], "points": 2, "all": [t("income_bracket", "<=", 2), t("primary_heating_fuel", "in", ETS2_FUELS)]},
    {"countries": ["Bulgaria"], "points": 2, "all": [t("income_bracket", "<=", 2), t("primary_heating_fuel", "==", "wood")]},
    {"countries": ["Bulgaria"], "points": 1, "all": [t("income_bracket", "<=", 3), t("elderly_count", ">=", 1)]},
    {"countries": ["Bulgaria"], "points": 1, "all": [t("income_bracket", "<=", 3), t("children_hh", "==", 1)]},
    {"countries": ["Bulgaria"], "points": 1, "all": [t("income_bracket", "<=", 3), t("insulation_count", "==", 0)]},
    # Poland: statutory definition (low income + low-efficiency dwelling; the high-expenditure condition is circular)
    {"countries": ["Poland"], "points": 2, "all": [t("income_bracket", "<=", 3), t("insulation_count", "==", 0)]},
    {"countries": ["Poland"], "points": 1, **t("income_bracket", "<=", 2)},
] + [c for c in SCHEMES if c["countries"][0] in ("Hungary", "Italy", "Spain")]

STRATEGIES = {
    "note": ("Coded from qual/excerpts.csv by coder 1 (16 Dec 2026). Income brackets are the survey's national deciles; monetary "
             "thresholds were mapped to brackets approximately (see each strategy's note). Rules that use energy cost or spending "
             "(Italy's PNIEC indicator, Poland's high-expenditure condition, Spain's 2M/M2 monitoring) are not coded because energy "
             "cost defines the label. Survey variables cannot represent disability, receipt of social assistance, ISEE assets, "
             "energy certificates or district-heating price bands."),
    "strategies": {
        "Current support schemes": {
            "countries": ["Bulgaria", "Hungary", "Italy", "Poland", "Spain"],
            "source_doc_id": ["BG04", "HU03", "HU04", "HU05", "IT01", "PL03", "PL04", "ES04"],
            "source_excerpt_id": ["E06", "E07", "E11", "E12", "E13", "E15", "E21", "E22", "E25", "E26"],
            "conditions": SCHEMES,
            "note": ("Hungary's regulated price for average consumption applies to every household (E11) and cannot rank households; "
                     "only its targeted parts are coded. Poland's housing allowance also caps floor area relative to a normative "
                     "area (approximated by H3 <= 3, i.e. up to 90 m2) and requires housing costs; Bulgaria's heating aid includes "
                     "disability groups and social-assistance recipients; Italy's bonus also goes to Assegno di inclusione recipients "
                     "and uses ISEE (income + 20% of assets, own equivalence scale); Spain's bono also covers IMV recipients and "
                     "victims of gender violence. None of these is in the survey."),
        },
        "Statutory definitions and plans": {
            "countries": ["Bulgaria", "Hungary", "Italy", "Poland", "Spain"],
            "source_doc_id": ["BG03", "BG05", "PL01", "PL02", "PL05", "HU03", "HU04", "HU05", "IT01", "ES04"],
            "source_excerpt_id": ["E02", "E03", "E04", "E09", "E10", "E18", "E19", "E20", "E24", "E11", "E12", "E13", "E15",
                                  "E25", "E26"],
            "conditions": DEFINITIONS,
            "note": ("Only Bulgaria and Poland have statutory or planned identification rules that differ from their support "
                     "schemes; for Hungary, Italy and Spain the scheme rules are repeated. Poland's low-efficiency criterion (43% "
                     "worst buildings, E20) is approximated by 'no insulation'; Bulgaria's typical-cost criterion by the groups that "
                     "carry the 1.3 vulnerability coefficient and by uninsulated dwellings."),
        },
    },
}


def main():
    c = pd.DataFrame(CORPUS, columns=["doc_id", "document", "country", "type", "date", "url", "inclusion_reason", "source_level",
                                      "status"])
    c["accessed"] = ACCESSED
    old = pd.read_csv(ROOT / "qual/corpus.csv")
    keep = old[~old.doc_id.isin(c.doc_id)].copy()
    keep["source_level"] = keep.type.str.contains("fiche|Project page|press", case=False).map({True: "secondary", False: "primary"})
    keep["status"] = keep.status.where(~keep.doc_id.isin(["BG03", "IT03"]), keep.status)
    corpus = pd.concat([c, keep], ignore_index=True).sort_values("doc_id")
    corpus.to_csv(ROOT / "qual/corpus.csv", index=False)
    ex = pd.DataFrame([{"excerpt_id": e[0], "doc_id": e[1], "page": e[2], "excerpt": e[3], "original": e[4]} for e in EX])
    assert set(ex.doc_id) <= set(corpus.doc_id), set(ex.doc_id) - set(corpus.doc_id)
    ex.to_csv(ROOT / "qual/excerpts.csv", index=False)
    rows = [{"excerpt_id": e[0], "doc_id": e[1], "page": e[2], "excerpt": e[3], "code": k, "coder_1": int(k in e[5]),
             "coder_2": None, "note": ""} for e in EX for k in CODES]
    sheet = pd.DataFrame(rows)
    instr = pd.DataFrame({"One row per excerpt and code: repeat the excerpt_id for all ten codes.": [
        "Write 1 if the code applies and 0 if it does not (codebook.md).",
        "coder_1 and coder_2 work independently; coder 2 must not look at the coder_1 column (hide it before coding).",
        "Then run: python qual/kappa.py"]})
    with pd.ExcelWriter(ROOT / "qual/coding_sheet.xlsx") as w:
        sheet.to_excel(w, sheet_name="coding", index=False)
        instr.to_excel(w, sheet_name="instructions", index=False)
    blank = sheet.drop(columns=["coder_1", "coder_2"]).assign(coder_2=None)
    with pd.ExcelWriter(ROOT / "qual/coding_sheet_coder2_blank.xlsx") as w:
        blank.to_excel(w, sheet_name="coding", index=False)
        pd.DataFrame({"Instructions for coder 2": [
            "Read qual/codebook.md. For each row, write 1 in coder_2 if the code applies to the excerpt and 0 if it does not.",
            "Use the full source (qual/corpus.csv, url and page) if the excerpt is unclear. Do not consult coder 1.",
            "When done, save the file and run: python qual/merge_coder2.py, then python qual/kappa.py"]}).to_excel(
            w, sheet_name="instructions", index=False)
    for s in STRATEGIES["strategies"].values():
        assert set(s["source_doc_id"]) <= set(corpus.doc_id) and set(s["source_excerpt_id"]) <= set(ex.excerpt_id)
    (ROOT / "config/strategies.json").write_text(json.dumps(STRATEGIES, indent=1, ensure_ascii=False))
    print(f"corpus {len(corpus)} documents, {len(ex)} excerpts, {len(sheet)} coding rows; strategies:",
          {k: len(v['conditions']) for k, v in STRATEGIES['strategies'].items()})
    print(sheet.groupby("code").coder_1.sum().to_string())


if __name__ == "__main__":
    main()
