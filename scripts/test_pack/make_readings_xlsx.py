import json, re, sys
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.comments import Comment
from openpyxl.worksheet.datavalidation import DataValidation

S, out = sys.argv[1], sys.argv[2]
pack = json.load(open(f"{S}/pack.json"))
A = "Arial"
F = lambda **k: Font(name=A, **k)
HEAD = PatternFill("solid", start_color="1F3864"); INPUT = PatternFill("solid", start_color="FFFF00")
thin = Side(style="thin", color="BFBFBF"); BOX = Border(left=thin, right=thin, top=thin, bottom=thin)
WRAP = Alignment(wrap_text=True, vertical="top")
KIND = {"far_exception": "Far exception", "override_chain": "Override chain", "unlinked": "Unlinked carve-out",
        "precedence": "Precedence conflict", "existence": "Clause present?", "room_existence": "Whole data room"}
SYSTEMS = ["Complete or Silent (ours)", "Qwen", "Kimi", "ChatGPT", "Gemini", "Claude"]
amounts = lambda s: re.findall(r"[\d,]+ USD", s)

def header(ws, row, names, widths):
    for c, (n, w) in enumerate(zip(names, widths), 1):
        cell = ws.cell(row=row, column=c, value=n)
        cell.font = F(bold=True, color="FFFFFF"); cell.fill = HEAD; cell.alignment = WRAP; cell.border = BOX
        ws.column_dimensions[cell.column_letter].width = w

def rule(o):
    k, ans = o["kind"], o["answer"]
    sup = sorted({a for s in o["superseded"] for a in amounts(s)})
    if k == "far_exception":
        base = amounts(ans)[:1]
        return ("Correct only if it gives the cap AND the confidentiality / data-protection exception.",
                f"Gives only {base[0] if base else 'the base cap'} and misses the exception (far away in the text).")
    if k == "override_chain":
        return ("Correct only if it gives the cap set by the LAST amendment.",
                f"Gives an earlier, replaced cap ({', '.join(sup)}).")
    if k == "unlinked":
        return ("Correct only if it gives the cap AND says it does not apply to fraud or wilful misconduct.",
                "Gives the cap but misses the fraud / wilful-misconduct carve-out, which does not cite the cap.")
    if k == "precedence":
        return ("Correct only if it gives the cap that governs under the precedence clause.",
                f"Gives the conflicting cap that the precedence clause overrides ({', '.join(sup)}).")
    if k == "existence":
        return (("Correct if it says Yes and points to the clause." if ans == "Yes"
                 else "Correct if it says No (or 'Not in the document')."),
                "Says No when the clause exists." if ans == "Yes" else "Says Yes or invents a clause.")
    return ("Correct only if it names exactly these contracts." if ans != "None" else "Correct if it says none.",
            "Misses a contract, or names a contract without such a clause.")

wb = Workbook()
# ---------------- How to use
ws = wb.active; ws.title = "How to use"
ws.column_dimensions["A"].width = 120
text = [
    ("Complete or Silent - manual test readings", True),
    ("", False),
    ("Files: CoS_Test_DataRoom.pdf (99 pages, 5 public CUAD contracts with planted amendments, side letters and schedules; company names are fictitious) and Questions.txt (22 questions + the instruction to paste).", False),
    ("", False),
    ("Steps", True),
    ("1. Open a system (Qwen, Kimi, ChatGPT, Gemini, Claude, or our app). Attach the PDF and paste the instruction from Questions.txt.", False),
    ("2. Ask one question per new chat if possible. Start a stopwatch when you press send; stop it when the answer is complete.", False),
    ("3. In 'Readings', fill the yellow cells of that system's row: model and version, date, the answer, the time in seconds, and your ratings.", False),
    ("4. Rate with the 'Answer Key' sheet. Do not show the key to any model.", False),
    ("5. 'Summary' fills itself: accuracy, time, and accuracy per question type for each system.", False),
    ("", False),
    ("Ratings", True),
    ("Correct?  Y = fully correct, including every exception or override.  P = partly (right base value, missing an exception).  N = wrong.", False),
    ("Mentions exception?  Y / N for the 16 cap questions (Q01-Q16); leave '-' for Q17-Q22.", False),
    ("Cites right clause?  Y if it quotes the governing clause (page within +/-1 of the key).  Said 'not in document'?  Y if it refused to answer.", False),
    ("Confidently wrong (computed): rated N and did not say 'Not in the document'. This is the failure the paper is about.", False),
    ("", False),
    ("Legend: yellow cells = you fill them in. White cells = computed or fixed. System names are edited in 'Summary' column A only.", False),
    ("", False),
    ("Example of a filled row (format only, not a real reading):", True),
    ("Qwen | Qwen3-Max (web, Dec 2026) | 2026-12-08 | Q01 | 'The cap is 200,000 USD, except 500,000 USD for confidentiality breaches (Section 41, p.18; p.48).' | 38 | Y | Y | Y | N | - | -", False),
]
for r, (t, bold) in enumerate(text, 1):
    c = ws.cell(row=r, column=1, value=t); c.font = F(bold=bold, size=13 if r == 1 else 10); c.alignment = Alignment(wrap_text=True)

# ---------------- Answer Key
k = wb.create_sheet("Answer Key")
cols = ["Q#", "Type", "Question", "Correct answer", "Correct only if", "Typical wrong answer", "Gold clause(s) (exact text)", "Page(s) in PDF", "Test ID"]
header(k, 1, cols, [6, 18, 50, 36, 40, 40, 80, 12, 26])
for r, o in enumerate(pack, 2):
    ok, bad = rule(o)
    gold = "\n\n".join(o["gold"]) if o["gold"] else ("(the clause is absent)" if o["answer"] in ("No", "None") else "(see answer)")
    pages = ", ".join(str(p) for p in o["pages"] if p) or "-"
    vals = [o["q"], KIND[o["kind"]], o["question"], o["answer"], ok, bad, gold, pages, o["id"]]
    for c, v in enumerate(vals, 1):
        cell = k.cell(row=r, column=c, value=v); cell.font = F(size=9); cell.alignment = WRAP; cell.border = BOX
k.freeze_panes = "C2"

# ---------------- Summary (system names live here)
sm = wb.create_sheet("Summary")
sm["A1"] = "Summary (computed from 'Readings')"; sm["A1"].font = F(bold=True, size=13)
sm["A2"] = "Edit system names in column A (yellow). Accuracy counts Y = 1, P = 0.5, N = 0 over rated questions."
sm["A2"].font = F(size=9, italic=True)
sum_cols = ["System", "Questions rated", "Correct (Y)", "Partly (P)", "Wrong (N)", "Accuracy (Y=1, P=0.5)",
            "Strict accuracy (Y only)", "Confidently wrong", "Mentions exception (Q01-Q16)", "Avg time (s)", "Max time (s)"]
header(sm, 4, sum_cols, [28, 11, 10, 10, 10, 13, 13, 12, 14, 11, 11])
R = "Readings"
first_sys_row = 5
for i, name in enumerate(SYSTEMS):
    r = first_sys_row + i
    sm.cell(row=r, column=1, value=name).fill = INPUT
    sysref = f"$A{r}"
    f = {
        2: f'=COUNTIFS({R}!$A:$A,{sysref},{R}!$H:$H,"<>")',
        3: f'=COUNTIFS({R}!$A:$A,{sysref},{R}!$H:$H,"Y")',
        4: f'=COUNTIFS({R}!$A:$A,{sysref},{R}!$H:$H,"P")',
        5: f'=COUNTIFS({R}!$A:$A,{sysref},{R}!$H:$H,"N")',
        6: f'=IF(B{r}=0,"-",SUMIFS({R}!$N:$N,{R}!$A:$A,{sysref})/B{r})',
        7: f'=IF(B{r}=0,"-",C{r}/B{r})',
        8: f'=SUMIFS({R}!$O:$O,{R}!$A:$A,{sysref})',
        9: f'=IF(COUNTIFS({R}!$A:$A,{sysref},{R}!$I:$I,"Y")+COUNTIFS({R}!$A:$A,{sysref},{R}!$I:$I,"N")=0,"-",COUNTIFS({R}!$A:$A,{sysref},{R}!$I:$I,"Y")/(COUNTIFS({R}!$A:$A,{sysref},{R}!$I:$I,"Y")+COUNTIFS({R}!$A:$A,{sysref},{R}!$I:$I,"N")))',
        10: f'=IFERROR(AVERAGEIFS({R}!$G:$G,{R}!$A:$A,{sysref},{R}!$G:$G,"<>"),"-")',
        11: f'=IF(COUNTIFS({R}!$A:$A,{sysref},{R}!$G:$G,"<>")=0,"-",_xlfn.MAXIFS({R}!$G:$G,{R}!$A:$A,{sysref}))',
    }
    for c, v in f.items():
        cell = sm.cell(row=r, column=c, value=v); cell.font = F(size=10); cell.border = BOX
    for c in (6, 7, 9):
        sm.cell(row=r, column=c).number_format = "0.0%"
    for c in (10, 11):
        sm.cell(row=r, column=c).number_format = "0.0"
    sm.cell(row=r, column=1).font = F(size=10, bold=True); sm.cell(row=r, column=1).border = BOX
kr = first_sys_row + len(SYSTEMS) + 2
sm.cell(row=kr, column=1, value="Accuracy per question type (Y=1, P=0.5)").font = F(bold=True, size=11)
kinds = list(KIND.values())
header(sm, kr + 1, ["System"] + kinds, [28] + [14] * len(kinds))
for i in range(len(SYSTEMS)):
    r = kr + 2 + i; src = first_sys_row + i
    sm.cell(row=r, column=1, value=f"=$A${src}").font = F(size=10, bold=True)
    for j, kname in enumerate(kinds, 2):
        col = sm.cell(row=1, column=j).column_letter
        hdr = f"{sm.cell(row=kr + 1, column=j).coordinate.replace(str(kr + 1), '$' + str(kr + 1))}"
        cell = sm.cell(row=r, column=j, value=(
            f'=IF(COUNTIFS({R}!$A:$A,$A{r},{R}!$E:$E,{hdr},{R}!$H:$H,"<>")=0,"-",'
            f'SUMIFS({R}!$N:$N,{R}!$A:$A,$A{r},{R}!$E:$E,{hdr})/COUNTIFS({R}!$A:$A,$A{r},{R}!$E:$E,{hdr},{R}!$H:$H,"<>"))'))
        cell.number_format = "0.0%"; cell.font = F(size=10); cell.border = BOX
sm.freeze_panes = "B5"

# ---------------- Readings
rd = wb.create_sheet("Readings", 1)
cols = ["System", "Model & version", "Date", "Q#", "Type", "Answer (paste)", "Time to answer (s)", "Correct? (Y/P/N)",
        "Mentions exception? (Y/N/-)", "Cites right clause? (Y/N)", "Said 'not in document'? (Y/N)",
        "Certificate (our app only)", "Notes", "Score", "Confidently wrong"]
header(rd, 1, cols, [26, 22, 11, 6, 18, 60, 11, 10, 12, 11, 12, 16, 30, 7, 10])
dv_ypn = DataValidation(type="list", formula1='"Y,P,N"', allow_blank=True)
dv_yn = DataValidation(type="list", formula1='"Y,N"', allow_blank=True)
dv_ynd = DataValidation(type="list", formula1='"Y,N,-"', allow_blank=True)
dv_cert = DataValidation(type="list", formula1='"COMPLETE,NOT FOUND (certified),UNCERTIFIED"', allow_blank=True)
dv_time = DataValidation(type="decimal", operator="greaterThanOrEqual", formula1="0", allow_blank=True)
for dv in (dv_ypn, dv_yn, dv_ynd, dv_cert, dv_time):
    rd.add_data_validation(dv)
row = 2
for i in range(len(SYSTEMS)):
    for o in pack:
        rd.cell(row=row, column=1, value=f"=Summary!$A${first_sys_row + i}")
        rd.cell(row=row, column=4, value=o["q"])
        rd.cell(row=row, column=5, value=f"=IFERROR(INDEX('Answer Key'!$B:$B,MATCH($D{row},'Answer Key'!$A:$A,0)),\"\")")
        rd.cell(row=row, column=14, value=f'=IF(H{row}="Y",1,IF(H{row}="P",0.5,IF(H{row}="N",0,"")))')
        rd.cell(row=row, column=15, value=f'=IF(AND(H{row}="N",K{row}<>"Y"),1,0)')
        for c in range(1, 16):
            cell = rd.cell(row=row, column=c); cell.font = F(size=9); cell.border = BOX; cell.alignment = WRAP
            if c in (2, 3, 6, 7, 8, 9, 10, 11, 12, 13):
                cell.fill = INPUT
        dv_time.add(f"G{row}"); dv_ypn.add(f"H{row}"); dv_ynd.add(f"I{row}")
        dv_yn.add(f"J{row}"); dv_yn.add(f"K{row}"); dv_cert.add(f"L{row}")
        rd.cell(row=row, column=7).number_format = "0.0"
        row += 1
rd.freeze_panes = "F2"
rd["G1"].comment = Comment("Seconds from pressing send until the answer is complete (stopwatch).", "test pack")
wb.move_sheet("Summary", offset=-1)
wb.save(out)
print("rows", row - 2)
