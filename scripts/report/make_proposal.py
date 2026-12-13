import os, sys, matplotlib
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import cm
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_JUSTIFY, TA_CENTER
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.fonts import addMapping
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, KeepTogether, ListFlowable, ListItem

out = sys.argv[1]
fd = os.path.join(matplotlib.get_data_path(), "fonts", "ttf")
for n, f in [("DV", "DejaVuSans"), ("DV-B", "DejaVuSans-Bold"), ("DV-I", "DejaVuSans-Oblique"),
             ("DVS", "DejaVuSerif"), ("DVS-B", "DejaVuSerif-Bold"), ("DVS-I", "DejaVuSerif-Italic")]:
    pdfmetrics.registerFont(TTFont(n, os.path.join(fd, f + ".ttf")))
for fam, b, i in [("DV", "DV-B", "DV-I"), ("DVS", "DVS-B", "DVS-I")]:
    addMapping(fam, 0, 0, fam); addMapping(fam, 1, 0, b); addMapping(fam, 0, 1, i); addMapping(fam, 1, 1, b)

NAVY = colors.HexColor("#1F3864")
body = ParagraphStyle("b", fontName="DVS", fontSize=9.8, leading=13.8, alignment=TA_JUSTIFY, spaceAfter=5)
small = ParagraphStyle("s", parent=body, fontSize=8.2, leading=11, alignment=0, textColor=colors.HexColor("#444444"))
h1 = ParagraphStyle("h1", fontName="DV-B", fontSize=12.5, leading=16, spaceBefore=10, spaceAfter=5, textColor=NAVY, keepWithNext=1)
cell = ParagraphStyle("c", fontName="DV", fontSize=8.2, leading=10.4)
cellb = ParagraphStyle("cb", parent=cell, fontName="DV-B", textColor=colors.white)
S = []
P = lambda t, st=body: S.append(Paragraph(t, st))
def bullets(items):
    S.append(ListFlowable([ListItem(Paragraph(i, body), leftIndent=12, value="•") for i in items],
                          bulletType="bullet", start="•", leftIndent=12, bulletFontSize=8))
def table(rows, widths, note=None, highlight=None):
    data = [[Paragraph(str(c), cellb) for c in rows[0]]] + [[Paragraph(str(c), cell) for c in r] for r in rows[1:]]
    t = Table(data, colWidths=[w * cm for w in widths], repeatRows=1)
    st = [("BACKGROUND", (0, 0), (-1, 0), NAVY), ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#B8C2D6")),
          ("VALIGN", (0, 0), (-1, -1), "TOP"), ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F2F5FA")])]
    if highlight:
        st.append(("BACKGROUND", (0, highlight), (-1, highlight), colors.HexColor("#E3F4E8")))
    t.setStyle(TableStyle(st))
    items = [t] + ([Paragraph(note, small)] if note else [])
    if S and isinstance(S[-1], Paragraph) and S[-1].style.name == "h1":
        items.insert(0, S.pop())
    S.append(KeepTogether(items)); S.append(Spacer(1, 6))

P("Proposal: API credit for the experiments of the research paper “Complete or Silent”",
  ParagraphStyle("t", fontName="DV-B", fontSize=15.5, leading=20, textColor=NAVY, spaceAfter=4))
P("Team: Manas Vyas (112415121), Jaskaran Singh (112415090), Aniket Kadam (112415092), Khadija Reem (112415101), "
  "B.Tech CSE, IIIT Pune · Supervisor: Dr. Sumit Kumar Gupta · Date: 13 December 2026", small)
S.append(Spacer(1, 6))

table([["Request", "Amount", "Purpose"],
       ["Prepaid model API credit (one OpenRouter account)", "<b>US$ 100</b> of credit (US$ 105.50 charged to the card with the 5.5% fee); the plan needs US$ 96.52, the rest is margin", "Run the comparison and main experiments of the paper, target ACL 2027 (ARR deadline February 2027)"]],
      [5.6, 4.4, 7.0])

P("1. Purpose", h1)
P("Our system, Complete or Silent, answers questions over documents too long for any model to read at once, such as a data "
  "room of contracts, and attaches a certificate to every answer: <b>complete</b> (every exception, override and amendment "
  "that could change the answer was read), <b>not found, certified</b> (a measured miss probability), or <b>uncertified</b> "
  "with reasons. The method, the benchmark and the offline experiments are finished and documented. The free tier of the "
  "Google Gemini API (about 500 requests per model per day) is enough for development but not for the paper's final "
  "experiments, and it gives no access to the other models that reviewers will ask us to compare against.")

P("2. Results already obtained without paid credit", h1)
bullets([
    "On a realistic trap benchmark the certified system answered 18 of 20 questions correctly where the same system without "
    "certificates answered 9, with 0 false certificates out of 19 issued.",
    "The 'not found' guarantee is honest: stated and measured miss rates agree on documents of 130, 977 and 8,619 pages.",
    "A Certify-style 'sufficient evidence' checker issued 160 to 288 false certificates out of 288 on 1,000-page rooms; our "
    "method issued 1 and 8.",
    "A working local application answers questions on uploaded PDF, Word and HTML files, including scanned PDFs.",
])
P("These runs are small (30 questions) and use one model family. A strong paper needs full-size runs and comparisons with "
  "the models available on the market, which is what this request pays for.")

P("3. What the credit buys", h1)
table([
    ["Experiment", "Question it answers for reviewers", "Cost (US$)"],
    ["Claude Opus 5.5 reads the whole document (100-page rooms, all 104 questions; 1,000-page room, 100-question sample)",
     "Why not simply give the whole document to a frontier long-context model?", "27.72"],
    ["Qwen4-Max reads the whole document (100- and 1,000-page rooms)", "Does our method beat current market models?", "13.49"],
    ["Kimi K3 reads the whole document (100-page rooms; 1,000-page sample)", "Same, for a second market model", "13.44"],
    ["Final runs of our system and the plain baseline on Gemini flash-lite (781 questions, two model versions)",
     "Are the main results solid, with tight error bars?", "18.13"],
    ["Our system with Qwen 3.7 Plus as its reader (420 questions)", "Does the method depend on one model family?", "3.46"],
    ["Subtotal", "", "76.24"],
    ["Contingency 20% (re-runs, failures)", "", "15.25"],
    ["OpenRouter card fee 5.5%", "", "5.03"],
    ["<b>Total</b>", "", "<b>96.52</b>"],
], [8.2, 6.4, 2.4], note="Prices are the official per-token list prices on OpenRouter, retrieved 13 December 2026 "
   "(no markup on model prices; 5.5% fee on card purchases). Costs use our measured token counts per question and prompt "
   "caching, which makes repeated questions on one document 10 to 20 times cheaper. Claude's token counts are scaled by 1.3 "
   "for its tokenizer; Qwen and Kimi by 1.1 (our estimate). A 5-question dry run on each model confirms the cost before "
   "each full run.", highlight=9)

P("4. Options", h1)
table([
    ["Option", "Covers", "Total (US$)"],
    ["Minimum", "frontier, Qwen and Kimi baselines on the 100-page rooms; Qwen also at 1,000 pages; our main runs on 100-page "
                "rooms; our system on Qwen", "about 42"],
    ["<b>Recommended</b>", "everything in Section 3", "<b>about 97</b>"],
    ["Full", "adds the frontier and Kimi baselines on the 977-page real-contract room and our system on Kimi", "about 155"],
], [3.2, 11.4, 2.4], highlight=2)
P("With the minimum option, reviewers may object that the frontier baseline was not run at 1,000 pages. The recommended option "
  "covers every comparison a reviewer is likely to ask for. Unused contingency can fund part of the full option at the end.")

P("5. Why one OpenRouter account", h1)
bullets([
    "One prepaid balance gives access to Claude, Qwen, Kimi, Gemini and DeepSeek. A prepaid balance cannot overspend.",
    "Model prices are passed through at the providers' list prices with no markup; the only extra is the 5.5% card fee.",
    "Our code already uses this interface; only a small change for prompt caching is needed.",
    "The same key also runs our own application on any of these models.",
])

P("6. Cost controls and data policy", h1)
bullets([
    "Credit is prepaid; spending stops at the balance. The key is stored only on the project laptop, never in code or online.",
    "Every run first answers 5 questions; the measured cost per question is checked against this plan before the full run.",
    "A run is stopped if it exceeds its estimate by 25%. Interrupted runs resume where they stopped; nothing is paid twice.",
    "Every request logs its tokens and dollar cost, so the paper reports actual spend.",
    "Only public benchmark documents (CUAD contracts, CC BY 4.0, with fictitious planted clauses) are sent. No private, "
    "personal or institute documents.",
])

P("7. Phases and deliverables", h1)
table([
    ["Phase", "Work", "Deliverable"],
    ["1. Set-up", "account, key, caching support in the code, 5-question dry run on every model", "measured cost per question"],
    ["2. Main runs", "our system and the plain baseline, 781 questions", "main results table with error bars"],
    ["3. Baselines", "Claude Opus, Qwen and Kimi reading whole documents; our system on Qwen", "comparison table and cost table"],
    ["4. Paper", "results into the paper, human evaluation on a sample, submission", "paper submitted to ACL Rolling Review"],
], [2.6, 8.6, 5.8])

P("8. Request", h1)
P("We request approval of <b>US$ 100</b> of prepaid API credit, which costs <b>US$ 105.50</b> with the 5.5% card fee, for the "
  "recommended option (US$ 96.52 including contingency and fee; the remainder is a safety margin). Amounts are in US dollars and are charged in US dollars; the rupee amount depends on the exchange rate on the "
  "day of payment. A spending report from the run logs will be shared after Phase 3.")
S.append(Spacer(1, 18))
sig = Table([[Paragraph("Prepared by: ______________________<br/>(on behalf of the team)", cell),
              Paragraph("Approved by: ______________________<br/>Dr. Sumit Kumar Gupta", cell)]], colWidths=[8.5 * cm, 8.5 * cm])
S.append(sig)

def footer(c, d):
    c.saveState(); c.setFont("DV", 7.5); c.setFillColor(colors.HexColor("#666666"))
    c.drawString(2 * cm, 1.2 * cm, "Complete or Silent — API credit proposal")
    c.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {d.page}")
    c.restoreState()

SimpleDocTemplate(out, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.7 * cm, bottomMargin=1.8 * cm,
                  title="Complete or Silent: API credit proposal", author="Complete or Silent team").build(S, onFirstPage=footer, onLaterPages=footer)
print("ok")
