# Related work and novelty check (P0)

**Current verdict (after the second pass, 2026-11-28): GO, with three wording changes.**
See [Second pass](#second-pass-2026-11-28) below. In short: a *defeasible* certificate
already exists for protocol specifications (LASER), statistical recall certification with
known targets is old in legal document review (the TAR target method), and CONFLARE can
generate its calibration questions from the corpus itself. None of them does what Complete or
Silent does as a whole. The first-pass rows that the second pass corrected are marked
*(corrected 2026-11-28)*.

First pass, 2026-11-15. Sources: arXiv API (relevance-sorted queries below), arXiv abstract
pages for the closest papers. Semantic Scholar rate-limited the requests; ACL Anthology and
Google Scholar were not searched yet. **Not exhaustive.** Before submission: a second pass
on ACL Anthology / Scholar, and the authors read the closest papers in full.

Queries: conformal + retrieval; canary / synthetic / needle + calibration + long context;
contract / legal + exception / override / amendment / cross-reference + LLM;
completeness / abstention / absence + guarantee / certificate + long document; conformal +
label-free / unlabeled + retrieval; due diligence / data room / contract review + LLM.

## Verdict: GO, with a sharper claim

Nothing found does what Complete or Silent does as a whole. Two neighbours are close enough
that the paper must cite them and narrow its wording:

| Our claim | Closest work | What changes in our claim |
|---|---|---|
| closure certificate | **Certify** (Zhang & Sun, arXiv 2610.34684, Oct 2026): requirement hypergraph per question, Horn closure gives a certificate of the minimal *sufficient* passages, or abstention naming open requirements; open-web QA, 21M Wikipedia passages | "closure certificate" alone is not new. Ours is a **defeasibility closure**: everything that could *change or overturn* a found answer (exceptions, overrides, amendments, precedence) inside a document collection beyond the context window. Certify asks "do I have enough to derive the answer?"; we ask "can anything I have not read change it?". Contract clauses are typically sufficient *and* overridden elsewhere. |
| absence certificate with a calibrated miss rate | **CONFLARE** (Rouzrokh et al., arXiv 2404.04287, 2024): conformal similarity threshold so the answer is in the retrieved context with probability 1−α; **TRAQ** (Li et al., arXiv 2307.04642), **C-RAG** (Kang et al., arXiv 2402.03181): conformal guarantees for RAG answers / risks | conformal retrieval coverage is not new. Ours is **label-free and per document**: calibrated on canaries planted in the document itself, no labelled calibration questions; and the finding that canaries must imitate the *question* (type canaries) or the guarantee is false (25% measured vs 10% stated). |

## Closest papers by topic

### Certificates, sufficiency, absence
| Paper | What it does | Relation |
|---|---|---|
| Certify — Knowing When the Evidence Is Enough: Requirement-Directed Search with Horn-Closure Certificates (Zhang & Sun, 2026, arXiv 2610.34684) | sufficiency certificate by Horn closure over a requirement hypergraph; abstains naming open requirements; sound given correct retrieval and links | closest; sufficiency, not defeasibility; no calibrated absence; open web, not one huge document |
| When Absence Is Evidence (CROWN-QA; Min et al., 2026, arXiv 2608.04591) | benchmark: LLMs fail to tell a justified negative (complete coverage) from insufficient evidence | motivation for absence certificates; no method or guarantee |
| Judge, Retrieve, or Abstain (Badshah, 2026, arXiv 2608.17994) | Clopper–Pearson-calibrated thresholds for LLM judging with risk guarantees | statistical tooling; different task |
| Bounding Hallucinations: Merlin–Arthur protocols (Deiseroth et al., 2025, arXiv 2512.11614) | answer-or-abstain via mutual-information bounds | abstention guarantee for the answer, not for reading coverage |
| ProbeGuard — Certified abstention for medical LLM consensus (Wang, 2026, arXiv 2610.07570) | certified abstention bounding selective risk | answer-level, not document coverage |

### Conformal retrieval and RAG
| Paper | What it does | Relation |
|---|---|---|
| CONFLARE (Rouzrokh et al., 2024, arXiv 2404.04287) | conformal similarity cutoff; answer in context w.p. 1−α; calibration set of answerable questions | closest calibration; *(corrected 2026-11-28)* not "needs labelled questions": the paper allows an LLM to write one question and answer per sampled document of the same database. Guarantee is over the question distribution, not per document; the answer location is trusted from the generator, not known by construction |
| TRAQ (Li et al., NAACL 2024, arXiv 2307.04642) | end-to-end conformal correctness for RAG | labelled calibration |
| C-RAG (Kang et al., ICML 2024, arXiv 2402.03181) | certified generation-risk bounds for RAG | labelled calibration; risk of the answer |
| Principled Context Engineering for RAG (Chakraborty, 2025, arXiv 2511.17908) | coverage-controlled context filtering | labelled calibration |
| Conformal Factuality Control for Multi-Hop RAG (Rehman, 2026, arXiv 2609.38222) | conformal claim filtering | output side |
| Certified Domain Consistency (Manoharan, 2026, arXiv 2607.14157) | label-free conformal control of cross-domain contamination | label-free, but a different quantity |

### Legal structure, cross-references, amendments
| Paper | What it does | Relation |
|---|---|---|
| CRAwLeR — Cross-Reference Aware Legal Retrieval (Jalocha, 2026, arXiv 2606.21676) | detects legal cross-references for context-aware retrieval | forward references only; statutes |
| StrucChunk (Singh, 2026, arXiv 2610.26313) | structure-preserving legal chunking; resolves cross-references before embedding | forward references; no reverse index, no certificate |
| Poly-Vector Retrieval (Lima, 2025, arXiv 2504.10508) | separate embeddings for content and labels to resolve references | retrieval only |
| ViHERMES (Nguyen, 2026, arXiv 2602.07361) | multi-hop QA benchmark over regulations incl. amendment tracing | benchmark of amendments in regulations; no certificates; not contract data rooms |
| NitiBench+ (Akarajaradwong, 2026, arXiv 2611.03576) | temporal legal QA; amended or repealed statutes | temporal validity of statutes |
| GRAPH-GRPO-LEX (Dechtiar et al., 2025, arXiv 2511.06618) | contract graph ontology; LLM + GRPO extracts clause relationships and hidden dependencies | clause graph extraction; no QA, no completeness guarantee |
| PAKTON (Raptopoulos, 2025, arXiv 2506.00608) | multi-agent RAG for QA on long legal agreements | single agreements; no certificates |
| Towards a rigorous evaluation of RAG: due diligence (Martinon, 2025, arXiv 2507.21753) | evaluation of RAG for fund due diligence | evaluation; motivates the setting |

### Planted items / synthetic probes
No paper found that plants items into a document to calibrate a reader's miss rate on that
same document. Nearest: RCL (Ravuri, 2026, arXiv 2609.11023), synthetic APIs injected into
code repositories to detect insufficient retrieval; needle-in-a-haystack tests
(Kamradt 2023; RULER) measure models, not calibrate a system per document.

## What the paper must now say
1. Cite Certify, CROWN, CONFLARE, TRAQ, C-RAG, CRAwLeR / StrucChunk, ViHERMES in related
   work; position: *defeasibility* closure (not sufficiency) + *label-free per-document*
   calibration (not labelled conformal retrieval) + data rooms beyond the context window.
2. Do not call the closure certificate the first certificate for QA; call it the first
   certificate that nothing **unread can change** a found answer, for documents beyond
   the context window (to our knowledge, after this search).
3. An experiment that would answer the obvious reviewer question: Certify-style
   sufficiency checking on the trap benchmark (it would accept the base clause as
   sufficient and miss the override) — a strong, cheap baseline.

## Still to do (P0 second pass) — done 2026-11-28 except the reading by the authors; see below
- ACL Anthology and Google Scholar searches (2024–2026), especially ACL/EMNLP/NAACL 2025–26
  long-document and legal QA papers.
- Read Certify and CONFLARE in full (method sections) and confirm the distinctions above.
- Verify every bibliographic entry from official exports.
- **You:** read Certify, CONFLARE, CROWN, TRAQ, ViHERMES and CRAwLeR in full.

---

## Second pass (2026-11-28)

All searches on 2026-11-28. No personal data was sent in any request. **Still not exhaustive**
(see "Limits of this pass").

### Sources and how each behaved
| Source | Used how | Outcome |
|---|---|---|
| OpenAlex works API (`api.openalex.org/works?search=…&filter=publication_year:2023-2026`) | main bibliographic index; covers ACL Anthology DOIs (10.18653), TACL, ICLR/NeurIPS/ICML, ACM, arXiv | 40 queries, worked (one 429, retried with a 4 s gap) |
| ACL Anthology | paper pages for abstracts; `.bib` exports for every venue entry | the site search page is a client-side search and returns nothing without a browser, so Anthology papers were found through OpenAlex (ACL DOIs) and then read on the Anthology |
| OpenReview API v2 (`api2.openreview.net/notes/search`) | ICLR/NeurIPS/ICML/UAI/COLM 2025–26 | 12 queries worked; then a bot challenge (HTTP 403) blocked further requests and abstract fetches |
| arXiv API + arXiv HTML | ids, authors, abstracts; method sections of Certify, LASER and CONFLARE | worked |
| Semantic Scholar API | — | HTTP 429 on the first request (no key); not used |
| Google Scholar | — | no API; not queried directly. A general web search was used for 4 lookups (IDCR venue, unlabelled conformal calibration, the TAR target method, planted-fact recall) |
| DBLP | — | bot challenge; not used |
| doi.org (BibTeX content negotiation), PMLR pages | official BibTeX for ACM, MIT Press, NeurIPS, PMLR entries | worked |

Queries (OpenAlex unless marked): conformal retrieval coverage guarantee; conformal prediction
retrieval augmented generation; label-free conformal calibration retrieval; sufficiency
certificate question answering; sufficient context RAG; abstention guarantee long document QA;
selective QA abstain unanswerable retrieval; completeness guarantee retrieval exhaustive QA;
absence of evidence negative answer LMs; conformal abstention LLMs; learn-then-test risk
control retrieval; contract QA exceptions overrides; legal cross-reference retrieval (QA);
contract amendment tracking LM; legal clause precedence conflict LLM; defeasible reasoning
legal LMs; regulatory compliance QA citation; long legal document QA benchmark; contract clause
graph cross-reference; long-document QA agents beyond context window; chain of agents long
context; recursive tree navigation long document; needle in a haystack synthetic insertion;
canary insertion retrieval calibration; TAR stopping recall guarantee; certifying recall TAR;
target method recall e-discovery; synthetic questions conformal calibration; exhaustive
retrieval all relevant passages; recall guarantee RAG; when to stop retrieving / evidence
sufficiency agent; rules with exceptions LM reasoning; superseded information / document
versions QA; planted facts long-context benchmark; due diligence data room LM; MAUD; ACORD;
NoLiMa; LongBench v2; GraphReader; evidence completeness citation recall; notwithstanding
override contract LM; nested exceptions statutes LMs; proving absence retrieval guarantee;
statistical guarantee exhaustive document review LLM; multi-agent long document reading.
arXiv field queries: canary/canaries + conformal/calibration/retrieval; defeasible +
retrieval; conformal + unlabeled + retrieval; contract + exceptions/amendments; needle +
calibration; abstention + guarantee + coverage; title lookups for the papers below.
OpenReview: conformal retrieval; sufficient context abstention; long document QA agent;
conformal abstention; needle in a haystack; legal contract QA; evidence sufficiency
certificate; recall guarantee; label-free calibration; exception clauses; beyond context
window; unanswerable long context.

### Re-reading the two closest papers (method sections, arXiv HTML)
- **Certify** (arXiv 2610.34684). Sufficiency is a *monotone* Horn closure ("sufficiency is
  monotone in the context"). A found *rival* value blocks the answer ("violations change the
  decision to answer, never the closure"). Soundness assumes gold retrieval, correct
  requirements and exact linking; there is no statistical bound on missed evidence. Data:
  2WikiMultiHopQA, MuSiQue, HotpotQA, 21M Wikipedia passages. **Our distinction holds, with
  one nuance:** Certify does react to a contradicting value it happens to read. It does not
  search for qualifiers that state no rival value (exceptions, carve-outs, definitions,
  precedence rules), and it says nothing about unread ones.
- **CONFLARE** (arXiv 2404.04287). The calibration set is answerable questions; the paper
  allows them to be written by an LLM from documents sampled from the same database, and
  advises that they resemble the questions expected at inference. The guarantee is over the
  question distribution. **Our first-pass contrast ("needs labelled questions") was too
  strong** and is corrected above. What still separates us: canaries are *planted*, so the
  answer location is known by construction (no trust in a question generator); calibration is
  per document; and we measure what happens when calibration items do not resemble the
  question (25% measured vs 10% stated at 977 pages, docs/READINGS.md U4.7) and fix it with
  type canaries. CONFLARE states the resemblance as advice; we test it.

### New papers by topic

"Cite" = recommended for the paper, BibTeX added to `paper_cs/references.bib` under the key
shown. "Noted" = seen and judged; no citation needed unless space allows. **Weakens** says
whether the paper weakens one of our claims as currently worded.

#### A. Certificates, defeasibility, sufficiency
| Paper | Id / venue | What it does | Relation to CoS | Weakens |
|---|---|---|---|---|
| LASER: Defeasible Certificate Search for Long-Range Protocol Dependencies — Tang, Zhu (2026) | arXiv 2610.14552 · cite `tang2026laser` | proof-carrying search over RFC protocol specs; tracks *support* obligations and *defeater* obligations ("registered rules that could overturn h: errata, later versions, authority records"); an open defeater never certifies; returns warranted / refuted / unknown | the closest paper to our closure certificate **in kind**: a certificate that nothing stronger overturns the answer | **Yes**: "first certificate that nothing unread can change an answer" is no longer safe. Differences that remain: LASER's defeaters come from a *registry* of known errata and versions; ours must be *discovered* (reverse index plus a sweep for qualifiers that cite nothing). Its certificates span at most 29,472 tokens (fits a window); our rooms are 100–10,000 pages. No calibrated absence; protocols, not contracts |
| Citation-Closure Retrieval and Per-Rule Attribution for Real-World Regulatory Compliance QA (RefWalk, RegOps-Bench) — Ju, Lee (2026) | Findings EMNLP 2026, 2026.findings-emnlp.776; arXiv 2605.29742 · cite `ju2026citationclosure` | "evidence-set closure" by walking cross-document citations in national R&D regulations; per-rule attribution | uses the word *closure* for following citations outward | Mildly: "closure" over citations is taken. Ours also follows *reverse* links (what qualifies the found clause), includes qualifiers that cite nothing, and ends in a certificate, not a retrieval set |
| Sufficient Context: A New Lens on RAG Systems — Joren, Zhang, Ferng, Juan, Taly, Rashtchian (2025) | ICLR 2025; arXiv 2411.06037 · cite `joren2025sufficient` | an autorater labels whether context is sufficient; uses it for selective generation | sufficiency judgement, the thing a Certify-style baseline checks | No. It supports our point that sufficient ≠ complete: a base clause is sufficient and overridden elsewhere |
| Relevance Is Not Sufficient Evidence (RINSE) — Chen, Hua, Xiao (2026) | arXiv 2609.37469 · cite `chen2026relevance` | judges sufficiency of retrieved evidence before generation (coverage of question parts, an answer-offering passage, a small LM) | a cheap, model-light sufficiency baseline | No |
| Anytime-Valid Answer Sufficiency Certificates via Sequential Information Lift — Akter, Shihab, Sharma (2025) | arXiv 2510.06478 · noted | e-process stopping rule for *generation length*; "certificates control information sufficiency, not factual correctness" | name collision only | No |
| Learning Evidence Sufficiency Boundaries for Selective Answering — Sato et al. (2026) | arXiv 2609.01687 · noted | trains the abstain-to-answer transition on evidence chains | sufficiency training | No |

#### B. Statistical recall certification and calibration without labels
| Paper | Id / venue | What it does | Relation to CoS | Weakens |
|---|---|---|---|---|
| Engineering Quality and Reliability in Technology-Assisted Review — Cormack, Grossman (2016) | SIGIR 2016, doi 10.1145/2911451.2911510 · cite `cormack2016engineering` | **target method**: draw a random sample of relevant documents as targets; review until every target is retrieved; 95% reliability for 70% recall | the statistical ancestor of our canary budget: known positives certify the recall of a review, in legal e-discovery | **Yes**, for any claim that certifying a reading procedure's miss rate with known targets is new. What remains new: targets are *planted* (no human labelling, no relevant documents needed), per document and per question type, and the finding that targets must imitate the question |
| Certifying One-Phase Technology-Assisted Reviews — Lewis, Yang, Frieder (2021) | CIKM 2021, doi 10.1145/3459637.3482415 · cite `lewis2021certifying` | statistically valid quantile-based stopping rules for TAR | same lineage; shows recall certificates are accepted practice in legal review | Same as above |
| Confidence Sequences for Evaluating One-Phase TAR — Lewis, Gray, Noel (2023) | ICAIL 2023, doi 10.1145/3594536.3595167 · noted | anytime-valid recall estimates for TAR | same lineage | No |
| Conformal prediction without knowledge of labeled calibration data — Flechsig, Pilz (2025) | arXiv 2509.10321 · cite `flechsig2025conformal` | conformal sets from unlabelled calibration data; coverage ≥ 1−α−β for a classifier of accuracy 1−β | "label-free conformal" exists in general | Mildly: say "without labelled questions, by planting items whose location is known", not just "label-free". Their route estimates labels; ours creates labelled items |
| Split Conformal Classification with Unsupervised Calibration — Mazuelas (2025) | arXiv 2510.07185 · noted | unsupervised calibration for classification | same | No |
| Two-Sided Conformal Evidence Sets for RAG — Jenkins, Cardei (2026) | arXiv 2611.10335 (ICTAI 2026) · cite `jenkins2026evidencesets` | conformal *support* and *refutation* sets for a claim; under FEVER shift both sides under-cover by up to 12.7 points | conformal coverage of evidence *against* a claim; its shift finding parallels our canary-mismatch finding | No: labelled calibration, short claims, not documents beyond the window |
| BalanceRAG: Joint Risk Calibration for Cascaded RAG — Jia et al. (2026) | Findings EMNLP 2026, 2026.findings-emnlp.1391 · cite `jia2026balancerag` | certifies threshold pairs for LLM-only → RAG → abstain cascades at a target risk | answer-level risk control with abstention | No: labelled calibration, answer risk |
| Mitigating LLM Hallucinations via Conformal Abstention — Abbasi Yadkori et al. (2024) | arXiv 2405.01563 · cite `yadkori2024conformal` | conformal bound on hallucination rate via self-consistency abstention | answer-level abstention guarantee | No |
| Know Your Limits: A Survey of Abstention in LLMs — Wen et al. (2025) | TACL 13, doi 10.1162/tacl_a_00754 · cite `wen2025know` | survey | context for "silent" | No |
| SConU (ACL 2025, 2025.acl-long.934); ConU (Findings EMNLP 2024); CAS conformalized agentic search (arXiv 2608.20771); IDCR (UAI 2026, PMLR 337) | noted | conformal uncertainty for LLM answers / agent retrieval / clinical retrieval volume | answer-side or domain-specific | No |

#### C. Legal and normative text: exceptions, overrides, amendments, cross-references, data rooms
| Paper | Id / venue | What it does | Relation to CoS | Weakens |
|---|---|---|---|---|
| COMPACT: Building Compliance Paralegals via Clause Graph Reasoning over Contracts (ACE benchmark) — Singh et al. (2026) | EACL 2026, 2026.eacl-long.377 · cite `singh2026compact` | typed clause graphs (definitional dependencies, **exception hierarchies**, temporal sequences) from 633 contracts; ACE: 4,700 multi-clause compliance scenarios; models 34–57% | closest on *contract* exceptions across clauses | **Partly**: modelling and benchmarking cross-clause exceptions in contracts is not new. Ours differs: qualifiers far apart in rooms of 100–10,000 pages (beyond the window), a reverse index across documents, and gold for the *certificate*, not only the answer |
| From Statute to Control Flow: Span-Grounded Deontic Trees for Defeasible Scope Parsing (NormBench) — Chen, Li, Wan, Yuan (2026) | KDD 2026, doi 10.1145/3770855.3817491; arXiv 2606.08932 · cite `chen2026deontic` | names **Silent Scope Omission**: a model applies a general rule and silently drops nested exceptions; 2,290 provisions; accuracy falls with defeater depth | measures the exact failure our closure certificate targets, at provision level | No (motivation). It is in-provision parsing, not retrieval over a room |
| Confidently Wrong: Exception Chain Collapse in Frontier LLM Rule Evaluation — Simpson, Kozak, Doake (2026) | arXiv 2607.23386 (working paper) · cite `simpson2026confidently` (optional) | nested UNLESS chains; frontier models fail and the failure drifts between model versions; SMT executes LLM-authored rules | motivation for exceptions | No |
| TimelyRAG (TimelyQABench) — Nam et al. (2026) | Findings EMNLP 2026, 2026.findings-emnlp.398 · cite `nam2026timelyrag` | ranking for "overlapping-evolving" regulations where amendments override earlier clauses | amendment handling in retrieval | No: ranking, no certificate |
| TrustRAG: Metadata-Governed RAG for Compliance-Oriented QA (AeroTrustBench) — Ge, Shi, Nie (2026) | EMNLP 2026, 2026.emnlp-main.1533 · cite `ge2026trustrag` | filters superseded or unauthorised evidence, refuses deterministically when nothing admissible remains, keeps unresolved conflicts; **assumes correct and complete governance metadata** | supersession and refusal, given metadata | No: we infer supersession from the text itself |
| Version- and Scope-Aware QA over Normative Documents — Wang et al. (2026) | arXiv 2609.18769 · noted | deployed system resolving version and scope by rules before generation | version-in-force | No |
| From Data Room to Report: End-to-End AI Support for M&A Legal Due Diligence (LEXI) — Hübers et al. (2026) | arXiv 2611.34120 (IEEE BigData 2026 workshop) · cite `hubers2026dataroom` | classify, extract with page provenance and prepare a report from a virtual data room; lawyers review | confirms the data-room setting is current practice | No: no completeness guarantee or certificate |
| MAUD — Wang et al. (2023) | EMNLP 2023, 2023.emnlp-main.1019 · cite `wang2023maud` | expert-annotated merger agreements | contract data | No |
| ACORD — Wang et al. (2025) | ACL 2025, 2025.acl-long.1206 · cite `wang2025acord` | expert-annotated clause retrieval for drafting | contract clause retrieval | No |
| ObliQA-MP (NLLP 2025, 2025.nllp-1.10); Legal RAG Bench (arXiv 2603.01710); LegalBench-RAG (arXiv 2408.10343); Multi-View Contract Graph (NORA 2026); NitiBench (EMNLP 2025) | noted | multi-passage regulatory QA; legal RAG benchmarks; contract KG | evaluation context | No |

#### D. Long documents beyond the window
| Paper | Id / venue | What it does | Relation to CoS | Weakens |
|---|---|---|---|---|
| AGORA: An Archive-Grounded Benchmark for Agentic Workplace Document Reasoning — Guo et al. (2026) | EMNLP 2026, 2026.emnlp-main.1237 · cite `guo2026agora` | 362 questions over 9,664 documents, 372M tokens, beyond any window; best model 59.4% | collection scale like ours | No: no qualifier traps, no certificates |
| The Bottleneck Is Retrieval, Not Reading — Banerjee et al. (2026) | Findings EMNLP 2026, 2026.findings-emnlp.2222 · cite `banerjee2026bottleneck` | similarity retrieval surfaces *any* relevant chunk far more reliably than *all* required chunks; chunking loses cross-passage references | independent evidence for our motivation (completeness, not relevance) | No |
| LongAgent — Zhao et al. (2024) | EMNLP 2024, 2024.emnlp-main.912 · cite `zhao2024longagent` | leader and member agents over 128k-token documents; inter-member checks | agent-chain family with Chain-of-Agents | No |
| GraphReader — Li et al. (2024) | Findings EMNLP 2024, 2024.findings-emnlp.746 · cite `li2024graphreader` | graph-structured agent exploration of long text | navigation family | No |
| Tree Navigation Without LLM Summaries (NavTree) — Jayraj, Goyal, Goyal (2026) | arXiv 2610.06902 · cite `jayraj2026tree` | summary-free tree navigation matches or beats RAPTOR at matched cost | RAPTOR-style trees; our reader also navigates a tree | No |
| Attribute or Abstain: LLMs as Long Document Assistants (LAB) — Buchmann, Liu, Gurevych (2024) | EMNLP 2024, 2024.emnlp-main.463 · cite `buchmann2024attribute` | attribution and abstention for long documents that fit the context | long-document abstention | No |
| DocAgent (EMNLP 2025); Self-Taught Agentic Long Context Understanding (ACL 2025); Chow-Liu ordering for Chain-of-Agents (arXiv 2603.09835); COSMIR (arXiv 2510.04568); LongBench v2 (ACL 2025) | noted | agents / benchmarks for long context | context | No |

#### E. Needles and planted items
| Paper | Id / venue | What it does | Relation to CoS | Weakens |
|---|---|---|---|---|
| NoLiMa: Long-Context Evaluation Beyond Literal Matching — Modarressi et al. (2025) | ICML 2025 (PMLR 267) · cite `modarressi2025nolima` | needles with minimal lexical overlap with the question; performance drops sharply with length | independent support for the type-canary finding: planted items that share words with the question overstate recall | No (supports) |
| Conflicting Needles in a Haystack — Kurfalı, Östling (2025) | EMNLP 2025, 2025.emnlp-main.1742 · cite `kurfali2025conflicting` | three contradictory needles; models pick one confidently, biased to repetition and recency | support for precedence / restatement traps | No |
| U-NIAH (ACM TOIS 2026); long-context-recall planted-fact study (GitHub, not peer reviewed) | noted | NIAH for RAG vs LLM; planted-fact recall by depth | measure models, not calibrate a system | No |

Re-confirmed: **no paper found that plants items into a document to calibrate a system's
miss rate on that same document.** The nearest are the TAR target method (real, human-labelled
targets) and CONFLARE (LLM-written questions over the corpus, trusted answer locations).

### Updated verdict: GO, with three wording changes
1. **Closure certificate.** Do not claim the first certificate that nothing unread changes an
   answer: LASER does that for protocol specifications with registered defeaters. Claim
   instead: *to our knowledge, the first certificate that no qualifier anywhere in a document
   collection beyond the context window (including qualifiers that cite nothing) changes a
   found answer, where qualifiers must be discovered rather than looked up in a registry.*
   Keep the Certify contrast (sufficiency vs defeasibility) but acknowledge that Certify blocks
   on a rival value it reads.
2. **Absence certificate.** Drop "all of these calibrate on labelled questions" for CONFLARE.
   Anchor the canary budget in the TAR target-method lineage (Cormack & Grossman; Lewis et al.)
   and state what is new: planted items whose location is known by construction, per document,
   per question type, and the measured finding that the items must imitate the question
   (consistent with NoLiMa's literal-overlap effect).
3. **Benchmark.** COMPACT/ACE and NormBench already test cross-clause exceptions within one
   contract or provision. Ours is distinctive in placing qualifiers far apart in rooms of
   100–10,000 pages, with gold for the certificate.

### Bibliography changes (`paper_cs/references.bib`)
- **Added** 27 entries (keys above). Venue entries are official exports: 13 ACL Anthology
  `.bib` files (key renamed to lastnameYEARword), 2 PMLR, 4 doi.org (ACM ×3, MIT Press ×1).
  arXiv entries checked against the arXiv API. `joren2025sufficient` was built from the arXiv
  record plus the OpenReview venue line (ICLR 2025 Poster) because OpenReview blocked the
  export.
- **Fixed** (verified errors; keys unchanged so `main.tex` still compiles):
  `li2023traq` (published at NAACL 2024; now the Anthology export), `kang2024crag` (ICML 2024,
  PMLR 235), `raptopoulos2025pakton` (EMNLP 2025; three co-authors were missing),
  `zhang2024chainofagents` ("and others" replaced by the full author list; pages and DOI),
  `jalocha2026crawler` (co-author William Michelsen missing), `singh2026strucchunk` (two
  co-authors missing), `nguyen2026vihermes` (title truncated; five co-authors missing).

### Limits of this pass
- Semantic Scholar, Google Scholar and DBLP could not be queried; OpenReview was blocked after
  12 searches. OpenAlex covers most of the same records, but its 2026 indexing can lag, so
  papers from the last weeks (EMNLP 2026 proceedings, NeurIPS 2026, arXiv November 2026) may
  be missing.
- Only Certify, LASER and CONFLARE were read at method level (by fetching the arXiv HTML and
  asking targeted questions); every other row is from the abstract. **You:** read LASER,
  COMPACT and the Cormack & Grossman target method in full, in addition to the first-pass list
  (Certify, CONFLARE, CROWN, TRAQ, ViHERMES, CRAwLeR).
- Before submission: one more pass over the EMNLP 2026 and NeurIPS 2026 proceedings and arXiv
  from 2026-11 onward.
