"""Markdown room -> PDF with the base-14 Times font (no ligatures, clean text extraction)."""
import re, sys
from xml.sax.saxutils import escape
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_JUSTIFY, TA_CENTER
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.pdfbase.pdfmetrics import stringWidth

src, out, title = sys.argv[1], sys.argv[2], sys.argv[3]
body = ParagraphStyle("body", fontName="Times-Roman", fontSize=10, leading=13, alignment=TA_JUSTIFY, spaceAfter=5)
h1 = ParagraphStyle("h1", fontName="Times-Bold", fontSize=18, leading=22, alignment=TA_CENTER, spaceAfter=14)
h2 = ParagraphStyle("h2", fontName="Times-Bold", fontSize=14, leading=18, spaceBefore=16, spaceAfter=8)
h3 = ParagraphStyle("h3", fontName="Times-Bold", fontSize=11.5, leading=14, spaceBefore=9, spaceAfter=4)
TYPO = {"’": "'", "‘": "'", "“": '"', "”": '"', "–": "-", "—": "-", " ": " "}

def inline(text):
    for a, b in TYPO.items():
        text = text.replace(a, b)
    text = escape(text)
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)

story = []
for line in open(src, encoding="utf-8"):
    line = line.rstrip("\n")
    if not line.strip():
        continue
    if line.startswith("# "):
        story.append(Paragraph(inline(title), h1))
    elif line.startswith("## "):
        story.append(Paragraph(inline(line[3:]), h2))
    elif line.startswith("### "):
        story.append(Paragraph(inline(line[4:]), h3))
    else:
        story.append(Paragraph(inline(line), body))

def footer(canvas, doc):
    canvas.saveState(); canvas.setFont("Times-Roman", 8)
    canvas.drawCentredString(A4[0] / 2, 28, f"Page {doc.page}")
    canvas.restoreState()

SimpleDocTemplate(out, pagesize=A4, leftMargin=56, rightMargin=56, topMargin=56, bottomMargin=56,
                  title=title, author="Complete or Silent test set").build(story, onFirstPage=footer, onLaterPages=footer)
