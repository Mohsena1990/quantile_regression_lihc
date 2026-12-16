"""Copies coder 2's column from qual/coding_sheet_coder2_blank.xlsx (filled blind) into qual/coding_sheet.xlsx for qual/kappa.py."""
from pathlib import Path
import pandas as pd
H = Path(__file__).parent
main = pd.read_excel(H / "coding_sheet.xlsx", sheet_name=None)
c2 = pd.read_excel(H / "coding_sheet_coder2_blank.xlsx", sheet_name="coding")[["excerpt_id", "code", "coder_2"]]
d = main["coding"].drop(columns="coder_2").merge(c2, on=["excerpt_id", "code"], how="left", validate="one_to_one")
main["coding"] = d[["excerpt_id", "doc_id", "page", "excerpt", "code", "coder_1", "coder_2", "note"]]
with pd.ExcelWriter(H / "coding_sheet.xlsx") as w:
    for k, v in main.items():
        v.to_excel(w, sheet_name=k, index=False)
print("coder 2 rows filled:", int(d.coder_2.notna().sum()), "of", len(d))
