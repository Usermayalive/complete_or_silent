# Requirements: Complete or Silent

Requirements, metrics, experiments, timeline and status for the research paper
**"Complete or Silent: Certified-Completeness Question Answering over Documents Beyond Any
Context Window"**.

Related files: `docs/IDEA_COMPLETE_OR_SILENT.md` (the idea end to end),
`docs/COMPLETE_OR_SILENT.md` (method), `docs/PAPER_PLAN.md` (phases).
`REQUIREMENTS.md` stays the requirements file of GNN PRUNER, whose engine this project
reuses.

Status: ✅ done · 🟡 partly done · ⬜ not started

---

## 1. Goal

Answer questions over documents too large for any language model (contracts, data rooms,
books; 100 to 10,000+ pages) so that every answer carries a certificate:

| Outcome | Certificate | Meaning |
|---|---|---|
| Found | **Closure (A)** | every exception, override, amendment and definition that could change the answer was read |
| Not found | **Absence (B)** | if the answer were in the document, it would have been found with probability ≥ α, measured on this document |
| Neither | **Uncertified** | the system says why (budget, no reliable calibration) |

**Target venue:** ACL 2027 via the February 2027 ACL Rolling Review deadline (check dates
on aclrollingreview.org). Fallback: the next ARR cycle (EMNLP 2027), then Findings, then
the NLLP workshop.

## 2. Constraints

| ID | Constraint |
|---|---|
| C1 | Runs on one laptop: 8 GB RAM, CPU only. No local language models (they froze the laptop); hosted APIs only. |
| C2 | API keys live only in `~/.zshrc`; never in the project, the chat or git. |
| C3 | Development on the Gemini free tier (about 500 calls per day per model). Paid runs only after the user approves the estimated cost. |
| C4 | Runs at 10,000 pages are run alone, with `caffeinate`. |
| C5 | Every reported number is measured, with its sample size and confidence interval. Nothing is reported that was not run. |
| C6 | Calibration and graph building use no model calls. |
| C7 | Cite by sentence id everywhere; quotes are always exact source text. |
| C8 | The old GNN PRUNER repository (tag `gnn-pruner-final`) is frozen; this project goes to a new repository. |

## 3. Foundation reused from GNN PRUNER

| ID | Requirement | Status |
|---|---|---|
| F1 | Document tree with sentence ids; `quote(ids)` returns exact text | ✅ |
| F2 | Chapters from the PDF outline; schedules as chapters; long text sliced | ✅ |
| F3 | Relevance gate (lexical best sentence, optional dense, contents screen, 3 rounds) | ✅ |
| F4 | Chapter workers (open / read / search / done, ≤ 4 steps) | ✅ |
| F5 | Central board: id verification, merging, definitions, free-text follow | ✅ |
| F6 | Forward links: definitions, cross-references (dependency rules) | ✅ |
| F7 | Citation checks and abstention | ✅ |
| F8 | Nested benchmark: CUAD rooms 130 / 977 / 8,619 pages; NarrativeQA libraries 119 / 1,001 / 9,988 pages; planted facts | ✅ |
| F9 | Evaluation runner: model judge, rescoring, gate readings, resume | ✅ |
| F10 | Two-hop facts for workers (0% in run 1) | ✅ bridge step (no model): contracts S two-hop coverage 0.17 → 0.83, correct 0/2 → 2/2 |
| F11 | Lower cost of widening the search on unanswerable questions | ✅ word-evidence filter + 2-step widening workers: absent questions 10.0 → 8.5 calls, total 297 → 278, same refusals |

## 4. Functional requirements (new)

### 4.1 Upload (once per document)

| ID | Requirement | Status |
|---|---|---|
| U2.1 | Qualifier cues → kinds: qualifies / overrides / amends / precedence | ✅ tested; exercised by the trap benchmark |
| U2.2 | Targets: section, schedule, defined term, other contract, "the foregoing" | ✅ tested |
| U2.3 | Targets resolve inside the sentence's own contract (its slices and schedules) | ✅ tested |
| U2.4 | Amendments resolve references into the contract their title names | ✅ tested; amendment-of-amendment fixed (traps) |
| U2.5 | Cues without a target are kept as unresolved (for the sweep) | ✅ tested |
| U2.6 | Filter noisy defined terms (party names, "Agreement", "Parties") | ✅ 197 → 18 term links on the 130-page room |
| U2.7 | Link precision ≥ 90% on a hand-checked sample of real links | 🟡 sheet ready: `docs/qualifier_check_sheet.md` (all 54 resolved section / term / schedule links of the 130-page room); **you:** rate it |
| U3.1 | Reverse index: node → every link pointing at it, its ancestors below the chapter, or its descendants | ✅ written, tested (far override, amendment, other contract excluded) |
| U3.2 | Reverse-index recall on planted far exceptions ≥ 95% | ✅ 96 / 96 far exceptions (traps S + M) |
| U4.1 | Mutation canaries per class (fact / clause / qualifier) from the document's own sentences | ✅ numbers and names mutated; queried by common words; plus type canaries for clause-type questions (see READINGS) |
| U4.2 | Canaries planted in a hidden copy of the index; the real index is never changed | ✅ tested; source sentence blanked in the copy |
| U4.3 | Gate rank of each canary's chapter recorded | ✅ room rank and within-unit rank |
| U4.4 | Split-conformal reading budget k(α, class) for α = 90 / 95 / 98% | ✅ room and unit tables; too few canaries → open everything |
| U4.5 | Score threshold for "any X in the room?" questions | ✅ built + tested; on traps2 M the lexical threshold is 0 (opens the whole room) — needs a semantic screen (READINGS) |
| U4.6 | Measured miss rate with Clopper–Pearson upper bound, stored with the tree | ✅ 2026-11-28: cached at `data/trees/<name>-<hash>.calibration.v2.json` under the tree's key (`upload.save_calibration` / `load_calibration`); dropped when the tree is rebuilt; old `data/sessions` copy read as fallback; stale or damaged files ignored; tested. Stores k, miss_at_k and miss_upper per class and α. Open: a cache made without CUAD is not recalibrated automatically when CUAD appears (delete it by hand) |
| U4.7 | Calibration uses no model calls and runs at 10,000 pages within 8 GB | ✅ 8,619 pages: 18–19 min, ≤ 804 MB |

### 4.2 Per question

| ID | Requirement | Status |
|---|---|---|
| Q1 | Question class (fact / clause / list / existence) and target α | ✅ pattern-based, tested |
| Q2 | Calibrated reading plan k(α, class) replaces the fixed k; named units always opened | ✅ wired into `ask(calibration=, alpha=)`; records the level reached |
| Q4.1 | Closure: forward links of every accepted item | ✅ `certify/closure.py`, tested |
| Q4.2 | Closure: reverse-index lookup of every accepted item | ✅ tested (override, amendment, subject-to) |
| Q4.3 | Closure: whole-document text sweep for unlinked qualifiers on the same subject (no model) | ✅ candidates ranked by shared words; unverified without a model |
| Q4.4 | Qualifier worker: one model call per batch; labels qualifies / overrides / irrelevant by sentence id | ✅ tested with a scripted judge; not yet run with a real model |
| Q4.5 | Repeat to a fixpoint or the budget; fixpoint = COMPLETE | ✅ tested (fixpoint and budget stop); precedence clause joins on the first override |
| Q5 | Precedence: explicit clause > later amendment > specific over general; superseded text marked, never dropped | ✅ `certify/precedence.py`, tested (amendment supersedes; schedules-prevail rule; earlier-dated amendment flagged) |
| Q6.1 | Closure certificate: forward / reverse / sweep counts, precedence, COMPLETE or not | ✅ `certify/certificate.py`, tested |
| Q6.2 | Absence certificate: chapters read, canaries, miss rate and bound, certified level | ✅ tested |
| Q6.3 | Uncertified outcome with a reason | ✅ budget / unverified sweep / conflict / too few chapters / no calibration |
| Q6.4 | Certificates as readable text and JSON | ✅ `text()` and `to_dict()` |
| Q7.1 | Answer order: main clause → qualifications → overrides, all cited | ✅ measured on saved answers (`scripts/check_answer_order.py`, no model): traps2 S, gemini-3.5-flash-lite, 22 checkable certified trap answers: in order 21/22, all cited 21/22, both 20/22 (READINGS). Still open: traps S rows have no stored pack_text (re-run needs model calls); the gemini-3.1 run is unfinished |
| Q7.2 | Independent verifier checks every answer sentence against its quotes | ✅ `certify/verify.py`; an unsupported sentence makes the certificate uncertified; tested |

### 4.3 Trap benchmark

| ID | Requirement | Status |
|---|---|---|
| T1 | Far exceptions 10 / 100 / 1,000+ pages away (same contract, schedule, other contract) | ✅ built; structural recall 96/96 |
| T2 | Override chains (an amendment of an amendment) | ✅ built; 83/84, superseded marked |
| T3 | Unlinked qualifiers (no section number) | ✅ built; 84/84 offered to the qualifier worker |
| T4 | Precedence conflicts with an order-of-precedence clause | ✅ built; 84/84 offered |
| T5 | Existence yes / no, in one contract and room-wide | ✅ traps2: per contract + room-wide (escrow; few per room, see data card) |
| T6 | Built by mutating real CUAD clauses; different seeds and texts from the calibration canaries | ✅ traps2: real CUAD clauses rewritten by a model into validated templates (10–24 per role), sources outside the S/M rooms |
| T7 | Gold per question: answer, required qualifiers, correct certificate | ✅ |
| T8 | ≥ 300 questions per size tier (S, M; L where the budget allows) | ✅ traps2: M 361, L 661 (8,782 pp); at 100 pages six rooms (S + new S2–S6, 34 disjoint contracts, 114–158 pp each) give 420 questions (408 trap + 12 room-wide); validator 0 problems; S and M rebuild byte-identically (READINGS T8). Open: `longbench_eval.py --tier` must accept S2–S6 before model runs; S2–S6 contracts also occur in traps2 M; question files not yet committed |
| T9 | Data card and licences (CUAD CC BY 4.0, NarrativeQA Apache 2.0, Gutenberg public domain) | ✅ `docs/TRAPS_DATA_CARD.md` |

## 5. Metrics

### 5.1 Certificate honesty (headline)

| Metric | Definition | Pass |
|---|---|---|
| Stated vs measured miss rate | canary-predicted miss rate vs the real miss rate on real clauses and planted facts | measured ≤ stated, within the 95% CI |
| False-certificate rate | "COMPLETE" with a missed required qualifier, or "absent" when present | ≤ 1 − α |
| Coverage at α | share of answers inside the k chapters opened | ≥ α |
| Certification rate | share of questions certified (not "uncertified") | reported; as high as honesty allows |

### 5.2 Answer quality

| Metric | Definition |
|---|---|
| Answer correctness | model judge, validated against human ratings |
| **Qualifier recall** (headline) | share of required exceptions / overrides / carve-outs the answer mentions |
| Override correctness | the right version wins (amendment, schedule, precedence) |
| Absence accuracy | correct vs wrong "not found" on existence questions |
| Evidence recall | gold sentences inside the evidence read |
| Citation precision / recall | ALCE-style |
| Faithfulness | share of answer sentences supported by their quotes |

### 5.3 Cost

Share of the document read; model calls, tokens and dollars per question; latency; all at
α = 90 / 95 / 98% (cost-of-certainty curves).

### 5.4 Components

Qualifier-graph link precision / recall (hand-checked sample); reverse-index recall on
planted far exceptions; ablation drops.

### 5.5 Human evaluation

Human-rated correctness and completeness (2 annotators, 50–100 answers); Cohen's κ;
model-judge agreement with humans.

### 5.6 Statistics

95% confidence intervals for every number: Clopper–Pearson for rates, bootstrap otherwise.
At least 300 questions per setting for the certificate metrics.

### 5.7 Metrics used by related work (for comparability)

| Line of work | Their metrics | We report too |
|---|---|---|
| Long-context (RULER, LongBench, Needle-in-a-Haystack, Lost in the Middle) | accuracy by length and position; F1 / ROUGE | accuracy by document size |
| RAPTOR, MemWalker, Chain of Agents | QuALITY accuracy, Qasper F1, NarrativeQA ROUGE | NarrativeQA judge score (+ ROUGE-L for reference) |
| RAG, GraphRAG | EM / F1, recall@k, MRR, LLM win rate | evidence recall, recall@k |
| ALCE, RAGAS | citation precision / recall, faithfulness | same |
| Conformal / abstention | coverage, set size, abstention rate, risk–coverage, AUROC, ECE | coverage, certification rate, risk–coverage |
| CUAD, ContractNLI, LegalBench | AUPR, precision at 80% recall, accuracy, F1 | clause evidence recall |

**New metrics nobody reports yet:** per-document stated-vs-measured miss rate,
false-certificate rate, qualifier recall, override correctness, cost of certainty.

## 6. Experiments

| ID | Research question | Experiment | Status |
|---|---|---|---|
| RQ1 | Do canaries predict the real miss rate on this document? | calibrate on canaries; measure on real CUAD clauses and planted facts at 100 / 1,000 / 10,000 pages | 🟡 with type canaries stated ≈ measured at 130 / 977 / 8,619 pages (gate level, no model); L has a library leak to fix with a held-out set; worker-level check still to do |
| RQ2 | Does closure find what others miss? | trap benchmark: ours vs the baselines (§7) | 🟡 first reading, traps S, n = 30: plain workers 11/30 → certified 30/30, certificates 30/30 right (READINGS) |
| RQ3 | Are certificates honest? | false-certificate rate vs α, with CIs | 🟡 `certify/report.py` computes it; traps v1: 0/30 false certificates (≤ 10%); traps2 runs in progress |
| RQ4 | What does certainty cost? | cost curves at α = 90 / 95 / 98% | 🟡 offline part done 2026-11-28 (`scripts/cost_curves.py`, `paper_cs/data/cost_*.dat`): calibrated k per class, chapters and token share per real question (traps2 M: 3.9 → 4.6 chapters, 2.3% of tokens, α 0.90 → 0.98), calls and tokens per question from saved runs (traps2 S: certify 2.1x calls of plain workers). Open: model-call cost on traps2 S and M with both models once those runs finish |
| RQ5 | Which parts matter? | ablations (§8) | 🟡 structural ablations (A1–A3, A6) and gate-level ablations (A4, A5) done, no model (READINGS); model-judged ablations and A7 to do |
| H1 | Do humans agree? | 2 annotators, κ, judge agreement | 🟡 pilot sheet ready, not rated |

**Decision after RQ1 / RQ3 (P3):** pass → full paper, ACL main · closure only → closure as
the main result, absence as analysis (main or Findings) · fail → analysis paper (Findings
or workshop).

## 7. Baselines

| ID | System | Status |
|---|---|---|
| B1 | Frontier long-context model with the whole document (S and M; L does not fit) | ⬜ needs budget |
| B2 | Strong RAG: BM25 + dense + reranker | 🟡 built and measured retrieval-only 2026-11-28 (`baselines/rerank.py`, `--system rerank`, `scripts/baseline_rerank.py`): BM25 + MiniLM, RRF, ms-marco cross-encoder, 400-token budget; contracts M hit 0.75; traps2 M precedence override in pack 0.01 (READINGS). Open: end-to-end answer run with a model (`--system rerank`) |
| B3 | Chain-of-Agents-style: sequential chunk workers + manager (re-implemented) | 🟡 `baselines/chain_of_agents.py` + `--system coa`, tested; not yet run (reads every chunk: ~12 calls / question at 130 pages) |
| B4 | Ours without closure / certificates (current workers) | ✅ |
| B5 | Ours, full | ✅ `--system workers_certify`; run on traps S (30 q) |
| B6 | A second answer model (closed or open) | ⬜ |
| B7 | Certify-style sufficiency baseline (stop when the evidence covers the question's requirements) | 🟡 simplified re-implementation measured with an oracle judge, no model (`baselines/sufficiency.py`, `scripts/baseline_sufficiency.py`): false certificates on traps2 M 288/288 (seeded), 207/288 (retrieval order), 160/288 (judge that rejects superseded clauses) vs CoS 8/288 (READINGS B7). Open: a model-judged run; existence and room-wide questions not covered |

## 8. Ablations

| ID | Removed part | Status |
|---|---|---|
| A1 | reverse index | ✅ structural (traps2 M): chains 70 → 0, far exceptions 72 → 44 |
| A2 | whole-document sweep | ✅ structural: carve-outs 65 → 0, precedence 69 → 0 |
| A3 | forward closure | ✅ structural: no effect on traps (serves definitions) |
| A4 | canaries (fixed k instead) | ✅ gate level, no model (`scripts/ablations_gate.py`): with no unit named, k = 3 misses 39% (contracts S) and 94% (contracts M, partly question ambiguity) of real questions; calibrated budgets stay honest. Deployed: named units ≤ 6 chapters are opened whole, so k matters only for larger units, where both reach all gold (0/84, traps2 M). Model-judged run not done |
| A5 | mutation canaries (template canaries instead) | ✅ gate level, no model: template canaries promise 98% at 3–5 chapters and miss 39% / 89% / 10% of real questions (contracts S / contracts M / traps2 M); with the mutation query rule still 56% on contracts M; mutation + type canaries not optimistic at α 0.98 in any room. Model-judged run not done |
| A6 | precedence step | ✅ structural: superseded marked 130 → 127 / 144 |
| A7 | GNN gate (lexical gate instead) | ⬜ not measured: the trained CoarseGNN (`models/coarse_gnn_v2`) loads offline, but scoring a room needs sentence-transformers (MiniLM vectors), the old four-layer graph and a paragraph-to-chapter map; needs a separate run on S and M, alone |

## 9. Paper deliverables

| ID | Item | Status |
|---|---|---|
| D1 | Idea, method and plan documented | ✅ |
| D2 | ACL LaTeX template set up (from the GNN PRUNER paper) | ✅ |
| D3 | Related-work table from a systematic search (P0) | 🟡 second pass done 2026-11-28 (`docs/RELATED_WORK.md`, 27 bib entries added, 7 fixed): still GO, claims narrowed (LASER: defeasible certificate from a registry; TAR target method: known-positive recall certificates; CONFLARE allows model-written questions; COMPACT / NormBench: in-contract exceptions); paper related work updated. Open: Semantic Scholar, Google Scholar and DBLP could not be searched; **you:** read Certify, CONFLARE, LASER, COMPACT, CROWN, TRAQ, ViHERMES, CRAwLeR and the TAR target method in full |
| D4 | Formal definitions of "complete" and "absent" | ✅ `paper_cs/main.tex` §3 |
| D5 | Figures: system diagram, certificate examples, stated-vs-measured plot, cost curves, trap results table | 🟡 2026-11-28 in `paper_cs/main.tex` (pgfplots / TikZ): system diagram, stated-vs-measured plot (RQ1), cost curves (from `paper_cs/data`), sufficiency-vs-CoS trap table. Open: certificate examples; compile once (no TeX on this laptop) |
| D6 | Full draft: intro (BETA example), related work, problem, method, benchmark, experiments, limitations, ethics | 🟡 draft in `paper_cs/`; 2026-11-28: related work rewritten after the second literature pass, sufficiency and reranker baselines, gate ablations, cost figure and AI statement added. 6 PENDING marks left, all needing model runs: abstract numbers, baselines B1 / B3 and model-judged B2 / B7, RQ1 at worker level, RQ2 and RQ3 on traps2 with two models, RQ4 model-call cost curves |
| D7 | Limitations: exchangeability assumption, structure quality, cost of the long-context baseline | 🟡 drafted |
| D8 | Ethics: legal-advice disclaimer, data licences, AI-assistance statement | 🟡 AI-assistance statement written 2026-11-28; **you:** confirm its wording. Risks and data notes from `docs/ARR_CHECKLIST.md` still to add |
| D9 | Code + benchmark + data card, anonymised for review | 🟡 `scripts/make_review_release.sh` + `docs/REVIEW_README.md`: 156 files, package renamed to cos_qa, 0 identifying strings left, 281 offline tests pass on the release copy (READINGS D9). Open: build from the final committed tree; commit traps2_S2–S6 question files; set the real student-id pattern; choose a licence; test the CUAD rebuild alone |
| D10 | ARR responsible-NLP checklist; submission; arXiv preprint when allowed | 🟡 checklist drafted (`docs/ARR_CHECKLIST.md`, sections A–E, honest TODOs). Open: section D (annotators) all TODO, licence (B2), settings and data appendices, submission, preprint |

## 10. Timeline (from mid-November 2026)

| Weeks | Phase | Output |
|---|---|---|
| 1 | P0 literature search | related-work table, novelty go / no-go |
| 1–3 | P1 build the certificates | U2–U4, Q1–Q7 with tests |
| 2–3 | P2 trap benchmark | T1–T9 |
| 4 | P3 validity (make-or-break) | RQ1, RQ3, decision |
| 5–6 | P4 baselines | RQ2, RQ4 |
| 4–6 | P5 human evaluation | H1 |
| 6 | P6 ablations | RQ5 |
| 7–9 | P7 write and submit | paper, artefacts |

About 8–9 weeks of focused work, leaving 3–4 weeks of slack before the February 2027 ARR
deadline.

## 11. Tasks for the team

| ID | Task | When | Status |
|---|---|---|---|
| H-1 | Say go for P0 + P1 | now | ✅ 2026-11-12 |
| H-2 | Read the 8–10 closest papers | week 1–2 | ⬜ |
| H-3 | Approve about $200–400 API budget for B1 / B6 | before week 5 | ⬜ |
| H-4 | Find 2 annotators (law students ideal) | by week 4 | ⬜ |
| H-5 | Rate the pilot sheet `docs/fact_check_sheet.md` | week 2 | ⬜ |
| H-6 | Ask the supervisor (Dr. Sumit Kumar Gupta) to review and co-author | now | ⬜ |
| H-7 | Agree the author order | before the draft | ⬜ |
| H-8 | Create the new GitHub repository and send the URL | now | ✅ Usermayalive/complete_or_silent, pushed 2026-11-14 |
| H-9 | Review and edit the draft | weeks 7–9 | ⬜ |

## 12. Overall status

- Foundation (reused from GNN PRUNER): about 60% of the system, done.
- New research parts: about 5% (first U2 / U3 code with tests, documentation).
- Experiments, benchmark, baselines, human evaluation, paper: not started.
