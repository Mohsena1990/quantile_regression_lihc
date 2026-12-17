# Energy-specific hardship items in ENABLE.EU

Source: the codebook sheets of the raw workbook. Counts are low-income development households (`validity_energy_items.csv`).

**Not in the questionnaire:** inability to keep the home warm, arrears on utility bills, damp or mould, cutting back on other needs to pay
energy bills, disconnection.

**Asked, but only in Hungary and Spain** (of the five countries):

| Item | Wording and coding | Type | Hungary: answers / events | Spain: answers / events |
|---|---|---|---|---|
| C1A | Winter indoor temperature, 19 C or below | direct | 461 / 30 | 51 / 23 |
| C5B | "I don't pay much for heating; paying the bill is not a problem for me": not at all, not really | direct | 464 / 145 | 59 / 25 |
| C3 | Heats only the rooms in use | proxy: can be thrift | 465 / 165 | 64 / 37 |
| C4E | "My dwelling is too large for my family, with high heating costs, but I don't want/can't afford to move": somewhat, very much | proxy: also about dwelling size | 450 / 103 | 55 / 15 |
| C5D | "I use my garbage for heating so I've already managed to reduce my energy bill": somewhat, very much | proxy | 452 / 46 | 36 / 1 |

"Direct" and "proxy" are our own labels. There is no energy-specific hardship item for Bulgaria, Italy or Poland. Two items were asked
in all five countries but do not measure energy hardship: S7 (public aid for energy bills, a policy outcome) and S8 (difficulty living on
present income). Both are already in `validity.csv`.

Spain alone has 4 to 15 high-cost households per item under R0-R3 (at most 27 at tau 0.50), so its rows are marked "too few cases".
