import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

out = sys.argv[1]
fig, ax = plt.subplots(figsize=(16, 10.5))
ax.set_xlim(0, 160); ax.set_ylim(0, 105); ax.axis("off")
plt.rcParams["font.family"] = "DejaVu Sans"

C = {"prep": "#E8F0FB", "q": "#FFF4E0", "llm": "#FDE2E2", "cert": "#E3F4E8", "unc": "#FFE9C7", "dec": "#EFE6F7"}
EDGE = {"prep": "#2F5597", "q": "#B7791F", "llm": "#C0392B", "cert": "#1E7B45", "unc": "#B7791F", "dec": "#6B3FA0"}

def box(x, y, w, h, title, body="", kind="prep", fs=10):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.6",
                                fc=C[kind], ec=EDGE[kind], lw=1.6))
    ax.text(x + w / 2, y + h - 2.3, title, ha="center", va="top", fontsize=fs, fontweight="bold", color="#1a1a1a")
    if body:
        lines = title.count("\n") + 1
        ax.text(x + w / 2, y + h - 2.6 - 3.4 * lines, body, ha="center", va="top", fontsize=fs - 2, color="#333333", linespacing=1.25)
    return (x, y, w, h)

def arrow(a, b, side_a="r", side_b="l", text="", color="#444444", rad=0.0, tx=0, ty=0):
    def pt(bx, s):
        x, y, w, h = bx
        return {"r": (x + w + 0.4, y + h / 2), "l": (x - 0.4, y + h / 2), "t": (x + w / 2, y + h + 0.4),
                "b": (x + w / 2, y - 0.4)}[s]
    p, q = pt(a, side_a), pt(b, side_b)
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=16, lw=1.5, color=color,
                                 connectionstyle=f"arc3,rad={rad}"))
    if text:
        ax.text((p[0] + q[0]) / 2 + tx, (p[1] + q[1]) / 2 + ty, text, fontsize=8.5, color=color, ha="center",
                style="italic", bbox=dict(fc="white", ec="none", pad=0.6))

def path(points, text="", color="#444444", tpos=None):
    xs, ys = zip(*points)
    ax.plot(xs[:-1] + (xs[-1],), ys[:-1] + (ys[-1],), color=color, lw=1.5, solid_capstyle="round")
    ax.add_patch(FancyArrowPatch(points[-2], points[-1], arrowstyle="-|>", mutation_scale=16, lw=1.5, color=color))
    if text:
        ax.text(*tpos, text, fontsize=8.5, color=color, ha="center", style="italic", bbox=dict(fc="white", ec="none", pad=0.6))

ax.text(80, 103, "Complete or Silent — workflow", ha="center", va="top", fontsize=17, fontweight="bold")

# Lane 1: preparation
ax.add_patch(FancyBboxPatch((1, 72), 158, 26, boxstyle="round,pad=0.2,rounding_size=1", fc="#F7F9FC", ec="#C9D3E3", lw=1))
ax.text(3, 96.6, "A. Prepare the document (once; cached)", fontsize=11, fontweight="bold", color=EDGE["prep"], va="top")
d0 = box(3, 75, 20, 17, "Document", "PDF / DOCX / HTML /\nMarkdown, beyond any\ncontext window")
d1 = box(28, 75, 23, 17, "Picture pages?", "pages that are mostly\nimages are read once\nby a vision model", kind="llm")
d2 = box(56, 75, 24, 17, "Document tree", "chapters, sections,\nsentences with IDs;\nchapter summaries")
d3 = box(85, 75, 33, 17, "Qualifier graph +\nreverse index", "who qualifies, overrides or\namends what; for each clause,\nwhat points back at it")
d4 = box(123, 75, 34, 17, "Canary calibration", "plant real clauses (type canaries);\nmeasure misses -> reading budget\nk(alpha), Clopper-Pearson bound")
arrow(d0, d1); arrow(d1, d2); arrow(d2, d3); arrow(d3, d4)

# Lane 2: per question
ax.add_patch(FancyBboxPatch((1, 3), 158, 66, boxstyle="round,pad=0.2,rounding_size=1", fc="#FFFCF5", ec="#E8D8B5", lw=1))
ax.text(3, 67.6, "B. Answer a question (with a certificate)", fontsize=11, fontweight="bold", color=EDGE["q"], va="top")
q0 = box(3, 49, 20, 15, "Question", "e.g. 'What is X's\nmaximum liability\nunder Contract Y?'", kind="q")
q1 = box(28, 49, 24, 15, "Route + plan", "named contract? question\nclass; read k(alpha)\nchapters", kind="q")
q2 = box(57, 49, 26, 15, "Chapter workers", "LLM reads each chapter,\nposts exact sentence IDs\nto a shared board", kind="llm")
q3 = box(88, 49, 18, 15, "Answer\nfound?", "", kind="dec", fs=11)
arrow(q0, q1); arrow(q1, q2); arrow(q2, q3)
path([(140, 74.6), (140, 70.6), (40, 70.6), (40, 64.6)], "reading budget k(alpha)", EDGE["prep"], (72, 70.6))

# found branch
f1 = box(111, 49, 46, 15, "Closure loop (until nothing new)", "forward links (cited sections, definitions)\nreverse index (clauses pointing back)\nsweep: unlinked carve-outs -> qualifier worker", kind="llm")
arrow(q3, f1, color="#1E7B45")
ax.text(108.5, 59.5, "yes", fontsize=8.5, color="#1E7B45", ha="center", style="italic")
path([(114, 74.6), (114, 64.6)], "graph + index", EDGE["prep"], (124, 67.2))
f2 = box(111, 29, 22, 15, "Precedence", "later amendment wins;\n'schedules prevail';\nold clause = superseded")
f3 = box(137, 29, 20, 15, "Answer +\nverifier", "every sentence\nchecked against\nits quotes", kind="llm")
arrow(f1, f2, "b", "t"); arrow(f2, f3)
c1 = box(137, 6, 20, 16, "COMPLETE", "everything that could\nchange the answer\nwas read", kind="cert")
arrow(f3, c1, "b", "t", color="#1E7B45")
ax.text(152.5, 24.2, "verified,\nfixpoint", fontsize=8, color="#1E7B45", ha="center", style="italic")

# not found branch
n1 = box(76, 26, 30, 15, "Calibrated chapters\nall read?", "", kind="dec", fs=10)
arrow(q3, n1, "b", "t", color="#C0392B")
ax.text(95, 44.5, "no", fontsize=8.5, color="#C0392B", ha="center", style="italic")
c2 = box(76, 6, 30, 16, "NOT FOUND (certified)", "miss probability <= 1 - alpha,\nmeasured on this document's\nown canaries", kind="cert")
arrow(n1, c2, "b", "t", color="#1E7B45")
ax.text(95, 22.8, "yes", fontsize=8.5, color="#1E7B45", ha="center", style="italic")

# uncertified
u = box(3, 6, 66, 33, "UNCERTIFIED  (with reasons)", "", kind="unc", fs=11)
ax.text(36, 30, "budget ran out  -  sweep candidates not judged\n"
                "answer sentence not supported by its quote\n"
                "closure item did not fit the evidence pack\n"
                "fewer chapters read than the calibration asks\n"
                "no type canaries for a clause question\n"
                "not a contract: exceptions not checked",
        ha="center", va="top", fontsize=9, color="#333", linespacing=1.45)
path([(75.6, 33.5), (69.4, 33.5)], "", "#B7791F")
ax.text(72.5, 35.2, "no", fontsize=8.5, color="#B7791F", ha="center", style="italic")
path([(139, 28.6), (139, 24.0), (69.4, 24.0)], "verification failed / budget / unjudged", "#B7791F", (122, 24.0))

fig.savefig(out + ".png", dpi=220, bbox_inches="tight"); fig.savefig(out + ".pdf", bbox_inches="tight"); fig.savefig(out + ".svg", bbox_inches="tight")
print("ok")
