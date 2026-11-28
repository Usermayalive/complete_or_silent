"""Paid-run budget for Complete or Silent. Prices: official pages retrieved 2026-11-28
(platform.claude.com/docs/en/about-claude/pricing, aistudio.google.com/docs/pricing).
Token counts: project counter (rooms) and saved runs (per question). Claude Opus/Sonnet 5.5
use a newer tokenizer (~30% more tokens): Claude lines are scaled by 1.3."""
M = 1e6
CLAUDE_TOK = 1.3
ROOM = {"contracts_S": (88169, 42), "traps2_S": (96445, 62), "contracts_M": (589427, 109), "traps2_M": (638916, 361)}
S_ROOMS_Q = 62 + 358                     # traps2 S + S2..S6
# Claude (input, 1h cache write, cache read, output) $/MTok
OPUS = (4, 8, 0.20, 20); SONNET = (2, 4, 0.10, 10)
HAIKU55_LONG = (0.50, 1.0, 0.05, 2.50)   # prompts > 100K
HAIKU55_SHORT = (0.10, 0.20, 0.01, 0.50) # prompts <= 100K
OUT_FULL = 45                            # measured 32-43 output tokens per full-document answer

def full_doc(p, room, n=None):
    """1-hour cache: one write per room, then cache reads (run back to back within the hour)."""
    t, q = ROOM[room]; n = n or q; t *= CLAUDE_TOK
    return (t * p[1] + (n - 1) * t * p[2] + n * OUT_FULL * CLAUDE_TOK * p[3]) / M

# per question, measured on traps2 S (gemini 3.1 / 3.5 flash-lite runs): CoS ~16k in / 2.1k out; plain 7.8k / 0.43k
def systems(pin, pout, n, scale=1.0):
    return n * scale * ((16000 + 7800) * pin + (2100 + 430) * pout) / M

def coa(room, n, pin, pout):
    t, _ = ROOM[room]; chunks = t / 8000
    return n * (t * pin + (chunks + 1) * 300 * pout) / M

lines = {}
lines["B1 Opus 5.5 full doc, contracts S (42 q)"] = full_doc(OPUS, "contracts_S")
lines["B1 Opus 5.5 full doc, traps2 S (62 q)"] = full_doc(OPUS, "traps2_S")
lines["B1 Opus 5.5 full doc, contracts M (all 109 q)"] = full_doc(OPUS, "contracts_M")
lines["B1 Opus 5.5 full doc, traps2 M (sample 120 q)"] = full_doc(OPUS, "traps2_M", 120)
lines["B6 Sonnet 5.5, CoS + plain, traps2 S..S6 (420 q)"] = systems(SONNET[0], SONNET[3], S_ROOMS_Q, CLAUDE_TOK)
lines["Gemini paid, both flash-lite, CoS + plain, S rooms + traps2 M (781 q)"] = systems(0.30, 2.50, 781) + systems(0.25, 1.50, 781)
lines["B3 CoA 3.5 flash-lite paid, traps2 S (62 q)"] = coa("traps2_S", 62, 0.30, 2.50)
lines["B3 CoA 3.5 flash-lite paid, traps2 M (sample 60 q)"] = coa("traps2_M", 60, 0.30, 2.50)

def show(title, keys, extra=None):
    sub = sum(lines[k] for k in keys) + sum((extra or {}).values())
    print(f"\n{title}")
    for k in keys: print(f"  {lines[k]:7.2f}  {k}")
    for k, v in (extra or {}).items(): print(f"  {v:7.2f}  {k}")
    print(f"  {sub:7.2f}  subtotal\n  {0.2*sub:7.2f}  contingency 20%\n  {1.2*sub:7.2f}  TOTAL")

show("$100 PLAN", list(lines))
lines["B1 Sonnet 5.5 full doc, traps2 S (62 q)"] = full_doc(SONNET, "traps2_S")
lines["B1 Sonnet 5.5 full doc, contracts S (42 q)"] = full_doc(SONNET, "contracts_S")
lines["B1 Sonnet 5.5 full doc, contracts M (all 109 q)"] = full_doc(SONNET, "contracts_M")
lines["B1 Sonnet 5.5 full doc, traps2 M (sample 120 q)"] = full_doc(SONNET, "traps2_M", 120)
lines["B6 Haiku 5.5, CoS + plain, traps2 S..S6 (420 q)"] = systems(HAIKU55_SHORT[0], HAIKU55_SHORT[3], S_ROOMS_Q, CLAUDE_TOK)
show("$50 PLAN", ["B1 Opus 5.5 full doc, contracts S (42 q)", "B1 Opus 5.5 full doc, traps2 S (62 q)",
                  "B1 Sonnet 5.5 full doc, contracts M (all 109 q)", "B1 Sonnet 5.5 full doc, traps2 M (sample 120 q)",
                  "B6 Haiku 5.5, CoS + plain, traps2 S..S6 (420 q)",
                  "Gemini paid, both flash-lite, CoS + plain, S rooms + traps2 M (781 q)",
                  "B3 CoA 3.5 flash-lite paid, traps2 S (62 q)"])
print("\nWhy caching: Opus 5.5 on all 361 traps2 M questions, no cache: %.0f; with 1-hour cache: %.0f" % (
    361 * ROOM['traps2_M'][0] * CLAUDE_TOK * 4 / M, full_doc(OPUS, "traps2_M")))

print("\n=================== FINAL ===================")
L = {}
L["B1 Opus 5.5 whole doc, contracts S, all 42 q"] = full_doc(OPUS, "contracts_S")
L["B1 Opus 5.5 whole doc, traps2 S, all 62 q"] = full_doc(OPUS, "traps2_S")
L["B1 Opus 5.5 whole doc, contracts M, all 109 q"] = full_doc(OPUS, "contracts_M")
L["B1 Opus 5.5 whole doc, traps2 M, sample 100 q"] = full_doc(OPUS, "traps2_M", 100)
L["B6 Sonnet 5.5 CoS + plain, traps2 S + S2, 160 q"] = systems(SONNET[0], SONNET[3], 160, CLAUDE_TOK)
L["Gemini paid flash-lite x2, CoS + plain, S rooms + traps2 M, 781 q"] = systems(0.30, 2.50, 781) + systems(0.25, 1.50, 781)
L["B3 CoA flash-lite paid, traps2 M, sample 60 q"] = coa("traps2_M", 60, 0.30, 2.50)
def plan(title, keys):
    sub = sum(L[k] for k in keys)
    print(f"\n{title}"); [print(f"  {L[k]:6.2f}  {k}") for k in keys]
    print(f"  {sub:6.2f}  subtotal | +20% = {1.2*sub:6.2f} TOTAL")
plan("$100", list(L))
L["B1 Sonnet 5.5 whole doc, contracts M, all 109 q"] = full_doc(SONNET, "contracts_M")
L["B1 Sonnet 5.5 whole doc, traps2 M, sample 100 q"] = full_doc(SONNET, "traps2_M", 100)
L["B6 Haiku 5.5 CoS + plain, traps2 S..S6, 420 q"] = systems(HAIKU55_SHORT[0], HAIKU55_SHORT[3], 420, CLAUDE_TOK)
L["Gemini paid flash-lite x2, CoS + plain, S rooms only, 420 q"] = systems(0.30, 2.50, 420) + systems(0.25, 1.50, 420)
plan("$50", ["B1 Opus 5.5 whole doc, contracts S, all 42 q", "B1 Opus 5.5 whole doc, traps2 S, all 62 q",
             "B1 Sonnet 5.5 whole doc, contracts M, all 109 q", "B1 Sonnet 5.5 whole doc, traps2 M, sample 100 q",
             "B6 Haiku 5.5 CoS + plain, traps2 S..S6, 420 q", "Gemini paid flash-lite x2, CoS + plain, S rooms only, 420 q"])
