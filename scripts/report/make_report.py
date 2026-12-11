import os, sys
import matplotlib
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import cm
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak,
                                KeepTogether, ListFlowable, ListItem)

out, fig = sys.argv[1], sys.argv[2]
fd = os.path.join(matplotlib.get_data_path(), "fonts", "ttf")
pdfmetrics.registerFont(TTFont("DV", os.path.join(fd, "DejaVuSans.ttf")))
pdfmetrics.registerFont(TTFont("DV-B", os.path.join(fd, "DejaVuSans-Bold.ttf")))
pdfmetrics.registerFont(TTFont("DV-I", os.path.join(fd, "DejaVuSans-Oblique.ttf")))
pdfmetrics.registerFont(TTFont("DVS", os.path.join(fd, "DejaVuSerif.ttf")))
pdfmetrics.registerFont(TTFont("DVS-B", os.path.join(fd, "DejaVuSerif-Bold.ttf")))
pdfmetrics.registerFont(TTFont("DVS-I", os.path.join(fd, "DejaVuSerif-Italic.ttf")))
from reportlab.lib.fonts import addMapping
addMapping("DVS", 0, 0, "DVS"); addMapping("DVS", 1, 0, "DVS-B"); addMapping("DVS", 0, 1, "DVS-I"); addMapping("DVS", 1, 1, "DVS-B")
addMapping("DV", 0, 0, "DV"); addMapping("DV", 1, 0, "DV-B"); addMapping("DV", 0, 1, "DV-I"); addMapping("DV", 1, 1, "DV-B")

NAVY = colors.HexColor("#1F3864")
body = ParagraphStyle("b", fontName="DVS", fontSize=9.6, leading=13.4, alignment=TA_JUSTIFY, spaceAfter=5)
small = ParagraphStyle("s", parent=body, fontSize=8.2, leading=11, alignment=0, spaceAfter=3, textColor=colors.HexColor("#444444"))
h1 = ParagraphStyle("h1", fontName="DV-B", fontSize=15, leading=19, spaceBefore=12, spaceAfter=7, textColor=NAVY, keepWithNext=1)
h2 = ParagraphStyle("h2", fontName="DV-B", fontSize=11.5, leading=15, spaceBefore=9, spaceAfter=4, textColor=NAVY, keepWithNext=1)
h3 = ParagraphStyle("h3", fontName="DV-B", fontSize=10, leading=13, spaceBefore=6, spaceAfter=3, keepWithNext=1)
cell = ParagraphStyle("c", fontName="DV", fontSize=7.8, leading=9.8)
cellb = ParagraphStyle("cb", parent=cell, fontName="DV-B", textColor=colors.white)
title = ParagraphStyle("t", fontName="DV-B", fontSize=22, leading=27, alignment=TA_CENTER, textColor=NAVY, spaceAfter=10)
sub = ParagraphStyle("st", fontName="DV", fontSize=11.5, leading=16, alignment=TA_CENTER, spaceAfter=6)

S = []
P = lambda t, st=body: S.append(Paragraph(t, st))
def bullets(items, st=body):
    S.append(ListFlowable([ListItem(Paragraph(i, st), leftIndent=12, value="•") for i in items],
                          bulletType="bullet", start="•", leftIndent=12, bulletFontSize=8))
def table(rows, widths, note=None, bold_last=False):
    data = [[Paragraph(str(c), cellb) for c in rows[0]]] + [[Paragraph(str(c), cell) for c in r] for r in rows[1:]]
    t = Table(data, colWidths=[w * cm for w in widths], repeatRows=1)
    st = [("BACKGROUND", (0, 0), (-1, 0), NAVY), ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#B8C2D6")),
          ("VALIGN", (0, 0), (-1, -1), "TOP"), ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F2F5FA")]),
          ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3)]
    if bold_last:
        st.append(("BACKGROUND", (0, -1), (-1, -1), colors.HexColor("#E3F4E8")))
    t.setStyle(TableStyle(st))
    items = [t]
    lead = []          # keep the heading (and one intro paragraph) on the same page as the table
    while S and isinstance(S[-1], Paragraph) and len(lead) < 2 and (S[-1].style.name in ("h1", "h2", "h3") or
                                                                   (lead == [] and len(S) > 1 and isinstance(S[-2], Paragraph)
                                                                    and S[-2].style.name in ("h2", "h3"))):
        lead.insert(0, S.pop())
    items = lead + items
    if note:
        items.append(Paragraph(note, small))
    S.append(KeepTogether(items)); S.append(Spacer(1, 6))

# ------------------------------------------------------------------ cover
S.append(Spacer(1, 3.2 * cm))
P("Complete or Silent", title)
P("Certified question answering over documents too long for any model", sub)
P("Methodology and experimental report", sub)
S.append(Spacer(1, 1.2 * cm))
P("Status as of 11 December 2026", ParagraphStyle("d", parent=sub, fontSize=10))
S.append(Spacer(1, 1.6 * cm))
P("Team: Manas Vyas (112415121), Jaskaran Singh (112415090), Aniket Kadam (112415092), Khadija Reem (112415101)<br/>"
  "Supervisor: Dr. Sumit Kumar Gupta<br/>Department of Computer Science and Engineering, IIIT Pune",
  ParagraphStyle("n", parent=sub, fontSize=10, leading=15))
S.append(Spacer(1, 2.2 * cm))
P("Every number in this report was measured and logged in <font face='DV'>docs/READINGS.md</font> or in the run files under "
  "<font face='DV'>eval/runs/</font> of the project repository. Results that still need model runs on the final code "
  "are marked as such.", ParagraphStyle("x", parent=small, alignment=TA_CENTER, fontSize=8.6))
S.append(PageBreak())

# ------------------------------------------------------------------ summary
P("1. Summary", h1)
P("Systems that answer questions over very large documents, such as a data room of contracts, find a passage and answer "
  "from it. Two failures follow. A <b>found</b> answer can silently miss an exception, override or amendment written "
  "elsewhere, so it looks right and is wrong. A <b>not found</b> answer cannot tell absence from a failure to look. "
  "Complete or Silent attaches a certificate to every answer: <b>COMPLETE</b> (everything that could change the answer "
  "was read), <b>NOT FOUND, certified</b> (a miss probability of at most 1 − α, measured on the document itself), or "
  "<b>UNCERTIFIED</b> with the reasons.")
P("Main results so far:", h3)
bullets([
    "<b>Honest 'not found' guarantee.</b> Canaries made from the document's own sentences understate the miss rate "
    "(stated 2%, measured 60.9% when queried naively). <b>Type canaries</b>, real clauses looked up with a question's "
    "words, bring stated and measured miss rates into agreement at 130, 977 and 8,619 pages.",
    "<b>Exceptions found where plain reading fails.</b> On the first trap set, the certified system answered 30 of 30 "
    "questions correctly against 11 of 30 for the same workers without certificates, at +44% model calls. On the realistic "
    "trap set it answered 18 of the 20 questions plain workers also saw, against 9 of 20, with 0 false certificates out "
    "of 19 issued.",
    "<b>Sufficiency is not completeness.</b> A Certify-style reader, which stops once its evidence is sufficient, issued "
    "160 to 288 false certificates out of 288 on the 1,000-page trap rooms; our closure issued 1 and 8.",
    "<b>Retrieval cannot see precedence.</b> A strong BM25 + dense + reranker baseline held the clause that decides which "
    "cap prevails for 1% of precedence questions at the same budget; our closure held it for 4 of 5.",
    "<b>Every part earns its place.</b> Removing the reverse index drops amendment chains from 70/72 to 0/72; removing "
    "the sweep drops unlinked carve-outs and precedence from 65 and 69 to 0.",
    "<b>Deployable.</b> A local web app and command-line tool answer questions on any uploaded PDF, DOCX, HTML or "
    "Markdown file, including scanned PDFs, and were tested on real contracts.",
])
P("What is still to do before the paper's main table: final model runs on the final code, external model baselines "
  "(a frontier long-context model, Qwen, Kimi, RAPTOR, LightRAG, Chain-of-Agents), and a human evaluation (Section 8).")

# ------------------------------------------------------------------ problem
P("2. Problem and contribution", h1)
P("Example. A contract caps one party's liability at 12 months of fees (Section 12.3). On page 2,817 a schedule says "
  "that, notwithstanding Section 12.3, data-breach liability is capped at 5 million USD. On page 7,402 Amendment 2 "
  "replaces the cap with 24 months of fees. A system that finds Section 12.3 and answers '12 months' is wrong, and "
  "nothing in its answer says so. Contracts are written exactly like this: clauses are each sufficient on their own and "
  "are overridden elsewhere.")
P("Contributions:")
bullets([
    "<b>Closure certificate (defeasibility closure):</b> a fixpoint over a qualifier graph, a reverse index and a sweep "
    "for unlinked carve-outs, so that nothing unread can change a found answer. Prior work certifies that evidence is "
    "<i>sufficient</i> (Certify, 2026); we certify that it is <i>complete against exceptions</i>.",
    "<b>Absence certificate with label-free, per-document calibration:</b> canaries planted in the document itself, with "
    "split-conformal reading budgets and Clopper–Pearson bounds, and no labelled calibration questions.",
    "<b>Trap benchmark:</b> public CUAD contracts with planted far exceptions, amendment chains, unlinked carve-outs and "
    "precedence conflicts, from 100 to 8,782 pages.",
    "<b>Measured negative findings</b> that shape the method: naive and template canaries lie; room-wide certificates "
    "cost the whole room with any gate.",
])

# ------------------------------------------------------------------ methodology
P("3. Methodology", h1)
P("Figure 1 shows the whole workflow. Part A runs once per document and is cached. Part B runs for every question and "
  "ends in exactly one of the three certificates.")
S.append(Image(fig, width=17.2 * cm, height=17.2 * cm * 1822 / 2772))
P("Figure 1. Workflow of Complete or Silent. Red boxes call a language model; blue boxes are code without a model.", small)

P("3.1 Preparing a document", h2)
bullets([
    "<b>Reading the file.</b> PDF, DOCX, HTML and Markdown are parsed into a tree of chapters, sections, passages and "
    "sentences. Every sentence gets an ID, so any quote can be checked against the original. Pages that are mostly "
    "pictures (scanned pages, question banks) are sent once to a vision model and transcribed; the result is cached.",
    "<b>Qualifier graph.</b> Cue patterns find sentences that qualify ('subject to', 'shall not apply'), override "
    "('notwithstanding'), amend ('is deleted and replaced') or set precedence ('the Schedules shall prevail'). Targets are "
    "resolved inside the same contract: section numbers, defined terms, schedules. An amendment binds to the contract its "
    "title names. Party names and terms used everywhere are filtered out.",
    "<b>Reverse index.</b> For every clause, the list of sentences that point back at it. This is what finds an exception "
    "written far away from the clause it changes.",
    "<b>Canary calibration.</b> About 300 canaries are planted, one at a time, in a hidden copy of the document: "
    "<i>fact canaries</i> from the document's own sentences, queried with their most common words, and <i>type canaries</i>, "
    "real CUAD clauses of a known category from contracts outside the room, queried with the words of a question about "
    "that category. For each α (0.90, 0.95, 0.98) the reading budget k(α) is the split-conformal quantile of the canaries' "
    "ranks (ties count against the canary). The miss rate at k and its Clopper–Pearson 95% upper bound are stored.",
])
P("3.2 Answering a question", h2)
bullets([
    "<b>Routing and plan.</b> If the question names a contract, the search stays inside that contract and reads it whole. "
    "Otherwise the question class (fact, clause, existence, list) selects a canary table and the gate opens the top k(α) "
    "chapters of a BM25 ranking. Room-wide 'which contracts contain X?' questions use a calibrated score threshold.",
    "<b>Chapter workers.</b> One model call per chapter reads it and posts the exact sentence IDs that answer the question "
    "to a shared board. Posts with unknown IDs are rejected.",
    "<b>Closure loop</b> (only when an answer is found, and only for legal text). Starting from the answer's sentences, it "
    "adds (1) forward links: cited sections and kept definitions; (2) the reverse index: sentences pointing back; (3) a sweep "
    "over the contract for qualifiers and restatements that cite nothing, ranked by IDF-weighted overlap and judged by a "
    "qualifier worker as qualifies, overrides, amends, restates or irrelevant. It repeats until nothing new is added "
    "(fixpoint) or a budget is reached.",
    "<b>Precedence.</b> A later amendment supersedes what it amends (by amendment number, else by date). An explicit "
    "precedence clause ranks, for example, schedules over the body. Superseded clauses are kept and marked.",
    "<b>Answer and verifier.</b> The answer model writes the answer from the evidence pack, main clause first, then "
    "qualifications and overrides, citing each. An independent verifier call checks every answer sentence against its quotes.",
])
P("3.3 The three outcomes", h2)
table([
    ["Outcome", "Issued when", "What it promises"],
    ["COMPLETE", "the closure reached its fixpoint, nothing was skipped or left unjudged, every closure item fit in the evidence, "
                 "and the verifier supported every answer sentence", "every provision that could change the answer was read"],
    ["NOT FOUND, certified", "nothing was found and every chapter the calibration asks for at α was read by a worker that "
                             "did not fail", "if the answer were in the document, it would have been found with probability ≥ α "
                                             "(measured on this document's canaries)"],
    ["UNCERTIFIED", "anything else: budget ran out, sweep candidates not judged, an unsupported answer sentence, too few "
                    "chapters read, no type canaries for a clause question, or a document that is not legal text",
     "nothing; the reasons are listed"],
], [3.2, 7.8, 6.2])
P("3.4 Deployment", h2)
P("A local Streamlit app and a command-line tool wrap the method (<font face='DV'>scripts/app.sh</font>, "
  "<font face='DV'>scripts/ask.sh</font>). The app listens only on the local machine, logs every question and rating, "
  "and uses hosted models (Gemini by default) because the laptops have 8 GB of memory. Real-data testing added three "
  "rules, now the default: the search never widens to other contracts when one is named; references and definitions "
  "are scoped to the answer's own contract or its amendments; and the exception check runs only on legal text.")

# ------------------------------------------------------------------ benchmark
P("4. Benchmark", h1)
P("All rooms are built from CUAD (510 public contracts, CC BY 4.0). Trap rooms plant fictitious provisions with "
  "fictitious company names at a realistic density (at most 12 traps per contract). Every room is checked by a validator "
  "that re-reads the rendered text; the realistic set reports 0 problems.")
table([
    ["Set", "Pages", "Questions", "Content"],
    ["contracts S / M / L", "130 / 977 / 8,619", "42 / 109 / 176", "real CUAD questions with lawyer-marked gold spans, plus planted facts"],
    ["traps (v1) S / M", "139 / 1,034", "60 / 360", "templated traps; frozen, rebuilds byte-identically"],
    ["traps2 S", "144", "62", "real-style clauses: 12 × (far exception, override chain, unlinked carve-out, precedence, existence) + 2 room-wide"],
    ["traps2 S2–S6", "661 (five rooms)", "358", "same design on 29 more contracts (408 trap questions at 100-page size in total)"],
    ["traps2 M / L", "1,065 / 8,782", "361 / 661", "same design at 1,000 and 10,000 pages"],
], [3.3, 3.0, 2.4, 8.5])
P("Trap kinds: a <b>far exception</b> qualifies a liability cap from far away (same contract, a schedule or a side letter); "
  "an <b>override chain</b> replaces the cap by Amendment No. 1 and then No. 2; an <b>unlinked carve-out</b> removes the "
  "cap for fraud without citing it; a <b>precedence conflict</b> has two caps that disagree and a clause deciding which "
  "prevails. A manual test pack (99-page PDF, 22 questions, answer key and readings workbook) was produced for comparing "
  "commercial chat systems by hand.")

# ------------------------------------------------------------------ experiments
S.append(PageBreak())
P("5. Experiments and results", h1)
P("Models used so far: Gemini 3.5 flash-lite and 3.1 flash-lite on the free tier, on one CPU laptop with 8 GB of memory. "
  "Experiments marked 'no model' replace the language model with an oracle or measure retrieval only, so they isolate "
  "the method's structure.", small)

P("E1. Is the 'not found' guarantee honest? (RQ1, no model)", h2)
P("A canary's 'stated' miss rate is the 1 − α the certificate would claim; 'measured' is the share of real benchmark "
  "questions whose answer lies outside the k chapters.")
table([
    ["Canary design", "Room", "α = 0.90", "α = 0.95", "α = 0.98"],
    ["naive (half of its own words)", "130 pp", "", "", "stated 2%, measured <b>60.9%</b>"],
    ["fact canaries, common words", "977 pp", "25.4%", "16.9%", "4.2%"],
    ["fact canaries, common words", "8,619 pp", "23.5%", "17.6%", "7.6%"],
    ["<b>type canaries</b>", "130 pp", "6.7%", "0%", "0%"],
    ["<b>type canaries</b>", "977 pp", "10.9%", "1.8%", "1.8%"],
    ["<b>type canaries</b> (leak-free)", "8,619 pp", "5.6% (≤ 11.4)", "3.4% (≤ 8.5)", "3.4% (≤ 8.5)"],
], [4.6, 2.0, 3.4, 3.4, 3.8], note="Measured real miss rates against stated rates of 10%, 5% and 2%. Bracketed values are "
   "Clopper–Pearson 95% upper bounds. Planted single facts were missed 0 times at every α. Type canaries agree with the "
   "stated rate within the intervals at every size.")

P("E2. Certified vs plain workers, first trap set (RQ2; traps v1 S, 30 questions, Gemini 3.5 flash-lite)", h2)
table([
    ["Trap kind", "Plain workers correct", "Certified correct", "Calls per question"],
    ["far exception", "0 / 6", "6 / 6", "4.5 → 6.8"],
    ["override chain", "4 / 6", "6 / 6", "4.3 → 7.0"],
    ["precedence", "1 / 6", "6 / 6", "5.3 → 8.0"],
    ["unlinked carve-out", "0 / 6", "6 / 6", "5.0 → 7.2"],
    ["existence (3 yes, 3 no)", "6 / 6", "6 / 6", "7.8 → 10.2"],
    ["all", "11 / 30", "<b>30 / 30</b>", "5.4 → 7.8 (+44%)"],
], [4.6, 4.0, 4.0, 4.6], bold_last=True, note="Run before a 29-bug correctness review; re-scored with the fixed scorer "
   "the result is unchanged. Caveats: n = 30, one room, one model, templated traps designed together with the system.")

P("E3. Realistic traps with a real model (traps2 S, Gemini 3.5 flash-lite)", h2)
table([
    ["Measure", "Certified system (30 questions)", "Plain workers (20 questions)"],
    ["Accuracy", "27 / 30 = 90% (≤ 97%)", "9 / 20 = 45% (≤ 65%)"],
    ["Same 20 questions", "18 / 20", "9 / 20"],
    ["Certificates issued", "19 / 30 = 63%", "—"],
    ["False certificates", "<b>0 / 19</b> (95% bound ≤ 15%)", "—"],
    ["Accuracy when certified / uncertified", "19 / 19 and 8 / 11", "—"],
    ["Model calls; input tokens per question", "11.5; 13,434", "5.6; 7,827"],
], [5.8, 5.8, 5.6], note="On the shared 20 questions: far exception 0/4 → 4/4, unlinked 0/4 → 3/4, precedence 1/3 → 3/3, "
   "override chain 4/4 → 4/4. Reasons for 'uncertified': unjudged sweep candidates (9), closure budget (2), unsupported "
   "answer sentence (2), not judged (1). This run used code from before the final defaults and the larger closure "
   "budget, and the plain run stopped at 20 questions on a rate limit; both are to be redone (Section 8).")

P("E4. What each part contributes (RQ5 structural ablations; traps2 M, 288 traps, oracle judge, no model)", h2)
table([
    ["Variant", "far exception", "override chain", "unlinked", "precedence", "superseded marked"],
    ["full", "72/72", "70/72", "65/72", "69/72", "130/144"],
    ["A1 no reverse index", "44/72", "<b>0/72</b>", "65/72", "69/72", "60/144"],
    ["A2 no sweep", "72/72", "70/72", "<b>0/72</b>", "<b>0/72</b>", "70/144"],
    ["A3 no forward links", "72/72", "70/72", "65/72", "69/72", "130/144"],
    ["A6 no precedence step", "72/72", "70/72", "65/72", "62/72", "127/144"],
], [4.0, 2.5, 2.6, 2.4, 2.5, 3.2], note="Required provisions reached. After the closure budget was raised (sweep of 96 "
   "candidates, 4 rounds), the full system reaches 72, 70, 66 and 72 of 72; certifiable cases rose from 223 to 283 of 288.")

P("E5. Sufficiency is not completeness (Certify-style baseline B7; 1,000-page trap rooms, oracle judge, no model)", h2)
table([
    ["Room", "System", "accuracy-proxy", "certified", "false certificates"],
    ["traps M", "CoS closure", "<b>282/288</b>", "282/288", "<b>1/288</b>"],
    ["traps M", "sufficiency, seeded with the base clause", "0/288", "288/288", "288/288"],
    ["traps M", "sufficiency, Certify reading order", "11/288", "288/288", "253/288"],
    ["traps M", "sufficiency, judge rejects superseded (upper bound)", "83/288", "288/288", "181/288"],
    ["traps2 M", "CoS closure", "<b>270/288</b>", "282/288", "<b>8/288</b>"],
    ["traps2 M", "sufficiency, seeded", "0/288", "288/288", "288/288"],
    ["traps2 M", "sufficiency, Certify reading order", "42/288", "288/288", "207/288"],
    ["traps2 M", "sufficiency, judge rejects superseded (upper bound)", "89/288", "288/288", "160/288"],
], [2.0, 7.0, 2.8, 2.6, 2.8], note="Simplified re-implementation of Certify from its paper (one Horn rule, BM25 order). The "
   "base clause names the party, contract and an amount, so it is sufficient; it is not complete. Sufficiency never "
   "answers precedence correctly (0/72 on both rooms). CoS false certificates are sweep misses (6 unlinked, 2 chains).")

P("E6. Strong retrieval baseline (B2: BM25 + dense + cross-encoder reranker, retrieval only)", h2)
table([
    ["Setting", "far exception", "override chain", "unlinked", "precedence"],
    ["traps2 M, rerank @400 tokens: base clause and every required provision in the pack", "0.82", "0.99", "0.75", "<b>0.01</b>"],
    ["traps2 S, same tokens as CoS, same 26 questions: rerank", "0.83", "0.83", "0.50", "0.00"],
    ["traps2 S, same tokens, same questions: CoS", "0.83", "1.00", "0.83", "<b>0.80</b>"],
], [7.6, 2.4, 2.4, 2.4, 2.4], note="On plain contract questions the reranker is strong (evidence hit 0.83 on contracts S and "
   "0.75 on M at 400 tokens, against 0.41–0.57 for plain top-k retrieval at 1,000–1,400 tokens). Precedence clauses share "
   "no words with 'What is the maximum liability of X?', so no retriever finds them; the closure does.")

P("E7. Calibration ablations (A4 fixed budget, A5 template canaries; no model)", h2)
table([
    ["Room (no contract named)", "fixed k = 3", "calibrated α = 0.98", "template canaries at α = 0.98"],
    ["contracts S (8 chapters)", "39.1% missed", "0% missed (7.7 chapters)", "39.1% missed (claims 2%)"],
    ["contracts M (55 chapters)", "94.4% missed", "0% missed (53.1 chapters)", "88.7% missed (claims 2%)"],
], [4.6, 3.2, 4.4, 5.0], note="A fixed budget gives no guarantee, and fixed-sentence ('template') canaries repeat the naive "
   "canary failure. The price of honesty without a named contract is reading most of the room. When the question names its "
   "contract (all benchmark questions do), the contract is read whole and k plays no part.")

P("E8. Cost of certainty (RQ4)", h2)
bullets([
    "<b>Named contract:</b> 1.5 chapters (17.8% of tokens) on the 130-page room and 1.3 chapters (2.35%) on the 977-page "
    "room, the same at every α. On traps2 M: 3.9 to 4.6 chapters (2.34% of the room) from α 0.90 to 0.98.",
    "<b>Room-wide questions</b> ('which contracts contain X?') cost 98–100% of the room with any gate: a dense or fused "
    "gate trims the budget by about 10% (k at α 0.98: 55 lexical, 50 dense, 49 fused, of 55 chapters).",
    "<b>Model calls:</b> certification costs 1.45× the calls of plain workers on traps S and 2.1× on traps2 S; uncertified "
    "and absence outcomes are the most expensive (about 14 to 15 calls).",
    "<b>Answer order</b> (main clause, then qualifications, then overrides, all cited): 20 of 22 checkable certified answers.",
])

P("E9. First real-model certificates on real CUAD text (contracts S, Gemini 3.1 flash-lite, 8 questions)", h2)
P("3 COMPLETE and 1 UNCERTIFIED on 4 clause questions (the verifier caught a date not present in the quote), 2 NOT FOUND "
  "at 98% on absent clauses, 2 COMPLETE on planted facts. The qualifier worker rejected 66 of 67 sweep candidates on real "
  "contracts, which have few carve-outs of the clauses asked about. On the same room the closure needs 2.7 items per "
  "question and reaches its fixpoint on 15 of 15 questions in 0.5 ms (no model).")

P("E10. Deployed testing on real documents", h2)
table([
    ["Test", "Before the real-data fixes", "After"],
    ["Termination for convenience, Berkeley Lights contract (the contract has none)",
     "'does not say', UNCERTIFIED; evidence from a different contract; 25–27 calls",
     "NOT FOUND at 98%, only the named contract read; 14 calls"],
    ["Licensee termination notice, Summa Four contract", "—", "'90 days' written notice', COMPLETE, from that contract only; 5 calls"],
    ["Cure period, Cardax contract", "evidence from other contracts", "'[***] (redacted), extendable while cure is pursued', COMPLETE; 4 calls"],
    ["Scanned 41-page physics question bank", "5,052 tokens of text; every answer 'does not say'",
     "35 picture pages transcribed once: 31,478 tokens; question 21 answered correctly (7 km/h, 2 m, 0.2); 13 calls, about 80 s"],
], [5.2, 5.4, 6.6], note="Each failure led to a fix that is now the default: routing ignores dates in contract titles, "
   "the search stays in the named contract, references are scoped to the contract, picture pages are transcribed, the "
   "calibrated chapters are always opened, and the exception check runs only on legal text.")

# ------------------------------------------------------------------ correctness, limits, next
P("6. Correctness work", h1)
bullets([
    "A five-reviewer audit of the certification code, with three independent skeptics per finding, confirmed 29 bugs; all "
    "were fixed with tests. Several could make a certificate overclaim (for example, counting chapters whose worker ran out "
    "of budget as read, or breaking canary ties optimistically).",
    "The trap benchmark found its own bugs, all fixed: colliding section numbers, unrealistic trap density, wrong gold in "
    "nested rooms, and a scorer that compared amounts as substrings.",
    "The test suite has 290 passing tests. Benchmark rooms rebuild byte-identically, and routing changes were checked on "
    "all 963 benchmark questions with 0 differences.",
])
P("7. Limitations", h1)
bullets([
    "Model runs so far are small (30 questions per run), use one model family, and ran on code from before the final defaults.",
    "Trap clauses are synthetic and were designed alongside the system; real CUAD questions and human evaluation must carry "
    "the external-validity claim.",
    "Unlinked carve-outs in wording no cue pattern covers are missed (5 of 72 at 1,000 pages). We did not tune the patterns "
    "to the benchmark; a learned cue detector is the fix.",
    "Room-wide certificates are expensive by nature (most of the room). Named-contract certificates are the practical case.",
    "The Certify comparison uses a simplified re-implementation. The rooms S2–S6 share contracts with the 1,000-page room.",
])
P("8. Next experiments", h1)
table([
    ["Experiment", "Purpose", "Needs"],
    ["Final runs of our system and plain workers on traps2 S + S2–S6 (420 questions) and traps2 M", "main result with tight intervals", "Gemini paid tier (a few dollars)"],
    ["Frontier model reading the whole document (S rooms; sample of M)", "'why not just use a long-context model?'", "Anthropic key; about $50"],
    ["Qwen and Kimi: whole-document and as our answer model", "market comparison; model independence", "OpenRouter or provider keys"],
    ["RAPTOR, LightRAG, Chain-of-Agents on S rooms", "open-source GitHub baselines", "free or paid Gemini"],
    ["Manual test pack on commercial chat apps", "accuracy and time by hand", "the team"],
    ["Human evaluation of 50–100 answers and certificates", "validity of the scorer and certificates", "2 annotators"],
], [7.0, 5.2, 5.0])
P("Budget approved: $50–100 in total (plan in <font face='DV'>docs/PAID_RUNS_PLAN.md</font>; prompt caching cuts the "
  "whole-document baseline on the 1,000-page room from about $1,199 to about $67 on Claude Opus 5.5).")

def footer(c, d):
    c.saveState(); c.setFont("DV", 7.5); c.setFillColor(colors.HexColor("#666666"))
    if d.page > 1:
        c.drawString(2 * cm, 1.2 * cm, "Complete or Silent — methodology and experimental report")
        c.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {d.page}")
    c.restoreState()

SimpleDocTemplate(out, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=1.8 * cm,
                  title="Complete or Silent: methodology and experimental report",
                  author="Complete or Silent team").build(S, onFirstPage=footer, onLaterPages=footer)
print("ok")
