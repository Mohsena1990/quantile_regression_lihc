"""Creates the empty coding sheet (refuses to overwrite one that exists). Coder columns are left blank for the two coders."""
from pathlib import Path
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation
from kappa import CODES
H = Path(__file__).parent; f = H / "coding_sheet.xlsx"
if f.exists(): raise SystemExit(f"{f} exists; not overwritten")
docs = pd.read_csv(H / "corpus.csv").doc_id.tolist(); wb = Workbook(); ws = wb.active; ws.title = "coding"
ws.append(["excerpt_id", "doc_id", "page", "excerpt", "code", "coder_1", "coder_2", "note"])
for c, w in zip("ABCDEFGH", (12, 10, 8, 70, 16, 10, 10, 30)): ws.column_dimensions[c].width = w
for c in ws[1]: c.font = Font(bold=True); c.fill = PatternFill("solid", fgColor="DDE6F0")
ws.freeze_panes = "A2"
for ref, vals in (("B2:B5000", docs), ("E2:E5000", CODES), ("F2:G5000", ["0", "1"])):
    v = DataValidation(type="list", formula1='"' + ",".join(vals) + '"', allow_blank=True); ws.add_data_validation(v); v.add(ref)
for r in range(2, 400): ws[f"D{r}"].alignment = Alignment(wrap_text=True, vertical="top")
n = wb.create_sheet("instructions")
for t in ("One row per excerpt and code: repeat the excerpt_id for all ten codes.", "Write 1 if the code applies and 0 if it does not (codebook.md).", "coder_1 and coder_2 work independently; neither looks at the other column.", "Then run: python qual/kappa.py"): n.append([t])
n.column_dimensions["A"].width = 90; wb.save(f); print("written", f)
