# ARR Responsible NLP Research checklist: draft answers (D10)

Draft answers for the ACL Rolling Review checklist, for the paper in `paper_cs/main.tex`.
Each answer says **where in the paper** a reviewer finds it, or **TODO** where the paper
does not say it yet. Drafted 2026-11-28 against the paper draft of that day.

- **Item wording** follows the ARR form as we know it (sections A–E). Check the live form on
  aclrollingreview.org before submitting: items are renamed or added between cycles.
- **Section numbers** are by position in the draft: 1 Introduction, 2 Related Work,
  3 Problem, 4 Method (4.1 qualifier graph, 4.2 calibrated reading and absence, 4.3 answer
  and certificate), 5 Benchmark, 6 Experiments (6.1–6.5 = RQ1–RQ5), then the unnumbered
  Limitations and Ethics Statement. LaTeX labels are given so the pointers survive edits.
- **An answer of "Yes" needs a section.** The form rejects a bare "Yes". Every TODO below is
  something to add to the paper (most fit in one appendix, see the end).

## Summary

| Item | Draft answer | Where | Gap to close |
|---|---|---|---|
| A1 limitations | Yes | Limitations | none (extend once traps2 results are in) |
| A2 risks | Partly | Ethics Statement | privacy of documents sent to hosted models; over-trust in certificates |
| B1 cite creators | Partly | §5, §4 | NarrativeQA, Gutenberg, MiniLM, cross-encoder not cited (if used) |
| B2 licences | Partly | Ethics Statement (CUAD only) | licences of NarrativeQA, Gutenberg, the model-written templates; our release licence |
| B3 intended use | TODO | — | intended use of the benchmark; CUAD's terms for derivatives |
| B4 personal data | Partly | Ethics Statement | names of real signatories remain in CUAD text |
| B5 documentation | Partly | §5, data card | point to the data card; language and domain |
| B6 statistics | Yes | §5, Table `tab:bench`; §6.1 | say that there is no train split |
| C1 models, budget, hardware | Partly | §6 intro | parameter counts unknown (hosted); totals of calls and tokens |
| C2 setup, hyperparameters | Partly | §4, §6.1 | settings table; no hyperparameter search |
| C3 descriptive statistics | Partly | §6.1, §6.3 | intervals for every rate; one run, one seed |
| C4 packages | Partly | §4 (BM25) | library versions; MiniLM / reranker models |
| D1–D5 human annotators | TODO | — | annotation not done yet; protocol, pay, consent, ethics review |
| E1 AI assistants | TODO | Ethics Statement has a `\pending` | statement drafted below |

## A. For every submission

### A1. Did you describe the limitations of your work?

**Yes. Section: Limitations (unnumbered, after §6).** It covers exchangeability of canaries
and real answers (absence certificates hold only if canaries rank like real answers), the
lexical gate (room-wide clause-type questions need most of the room), cue coverage of the
qualifier graph, the benchmark (templated traps designed together with the system,
liability caps only, one seed), the scale of the model-judged evaluation (30 questions,
small free models), and that a frontier long-context baseline cannot read the
10,000-page rooms.

*To do when results land:* the limitations also listed in `docs/TRAPS_DATA_CARD.md` (5 of
72 unlinked carve-outs at M use wording the cue patterns miss; few room-wide questions) and
the CUAD-dependence of type canaries: without a CUAD clause library only fact canaries are
available, and Table `tab:rq1` shows their stated miss rate is not met for clause questions.

### A2. Did you discuss any potential risks of your work?

**Partly. Section: Ethics Statement.** It says the system is a reading aid, not legal
advice, and that a certificate states what was read and how likely a miss is, never that an
answer is correct.

**TODO, add to the Ethics Statement:**
- **Over-trust.** A certificate may be read as "the answer is right". In legal and due
  diligence work this can lead to acting on a wrong answer. The certificate's wording and
  the "uncertified" outcome are the mitigation; say so.
- **Confidential documents.** The system sends document text to hosted model APIs. Real
  data rooms are confidential; users must check their provider's data terms or run a local
  model. The test app listens only on the local machine.
- **Absence certificates outside the calibrated setting.** On documents whose clause types
  the type-canary library does not cover, a "not found" certificate's level is not
  supported by evidence (Table `tab:rq1`, fact rows; see A1).

### A3 (older forms). Do the abstract and introduction summarise the main claims?

**Partly.** Abstract and §1 (contributions list) state the claims. The abstract carries a
`\pending` mark: update it to the final `traps2` numbers before submission.

## B. Did you use or create scientific artifacts?

**Yes.** Used: CUAD v1; NarrativeQA and Project Gutenberg texts (the book family of the
long benchmark; not in the paper's reported results so far); hosted language models;
MiniLM sentence embeddings and an MS MARCO cross-encoder (baselines and gate study only).
Created: the trap benchmark (`traps`, `traps2`: rooms are rebuilt from CUAD, questions and
gold are released), the clause templates of `traps2` (`eval/traps2/clause_templates.json`),
and the code.

### B1. Did you cite the creators of artifacts you used?

**Partly. Sections: §5 Benchmark (CUAD, `hendrycks2021cuad`), §4 Method (BM25,
`robertson2009bm25`).**

**TODO:**
- If the book results or the RQ1 "fact" rows use NarrativeQA questions or Gutenberg texts,
  cite NarrativeQA (Kočiský et al., TACL 2018) and Project Gutenberg. If not, say the paper
  uses CUAD only.
- Cite the embedding model (all-MiniLM-L6-v2, Sentence-Transformers, Reimers and Gurevych
  2019) and the cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`, MS MARCO) wherever the
  gate study (RQ1/RQ4) or the reranker baseline is reported.
- Name the hosted models with version and access date (gemini-3.5-flash-lite,
  gemini-3.1-flash-lite; §6 names them, add the dates of the runs).

### B2. Did you discuss the license or terms for use and/or distribution of any artifacts?

**Partly. Section: Ethics Statement** states CUAD is CC BY 4.0.

**TODO:**
- NarrativeQA is Apache 2.0; Gutenberg texts are public domain in the USA (the build strips
  the Project Gutenberg header and licence, as its trademark terms allow). Add if used.
- **Our release.** No licence is chosen yet for the code or the benchmark. A choice
  consistent with the sources: code under MIT or Apache 2.0; benchmark (questions, gold,
  templates) under CC BY 4.0, which keeps CUAD's attribution requirement. Decide and state.
- **Model-written templates.** The `traps2` clause templates were written by
  gemini-3.1-flash-lite (2026-11-14) from CUAD clauses. Check the Gemini API terms for
  releasing generated text, and state the result.
- CC BY 4.0 asks that changes be indicated: say that the rooms are CUAD contracts with
  planted, fictitious provisions (the data card already says so).

### B3. Is your use of existing artifacts consistent with their intended use? For artifacts you create, do you state the intended use?

**TODO.** CUAD is released for research on contract review under CC BY 4.0, which allows
derivatives with attribution, so building rooms from it is consistent. Add one sentence to
§5 or the Ethics Statement: the benchmark is intended for research on long-document
question answering and certification, **not** for evaluating or giving legal advice about
the real parties to the CUAD contracts (the planted provisions are fictitious). The data
card's "Responsible use" section has the wording.

### B4. Did you check the data for information that names or uniquely identifies individual people, or offensive content, and protect or anonymise it?

**Partly. Section: Ethics Statement** (planted provisions and company names are
fictitious).

**TODO:** CUAD contracts are public filings (US SEC EDGAR) and contain the names, titles and
sometimes addresses of real signatories and notice contacts, as filed. We did not remove
them and add none. State this, and that CUAD's own redactions (`[***]`, confidential
treatment) are kept. No offensive content check was run; contracts are unlikely to need
one, but say so plainly rather than claim a check.

### B5. Did you provide documentation of the artifacts (domains, languages, phenomena, demographics)?

**Partly. Section: §5 Benchmark** describes the rooms and the trap kinds.
**`docs/TRAPS_DATA_CARD.md`** (in the review archive) is the full documentation: versions,
what is planted, gold fields, sizes, how the templates were made and validated, licences,
known limitations, responsible use.

**TODO:** cite the data card from §5 ("see the data card in the supplementary material");
state the language (English) and domain (US commercial contracts, CUAD's 25 contract
types); demographic groups do not apply.

### B6. Did you report relevant statistics (number of examples, splits)?

**Yes. Section: §5, Table `tab:bench`** (pages and questions per room, per trap kind), and
§6.1 (number of canaries and of real clause questions per room, in the caption of Table
`tab:rq1`).

**TODO:** one sentence that there is **no training split**: nothing is trained; the
calibration uses canaries planted in the document under test, not labelled questions, and
every benchmark question is a test question. Also say that the type-canary library is built
from CUAD clauses and how it is kept apart from the test contracts (the `traps2` templates
were drawn from contracts outside the S and M rooms, data card "How the clause templates
were made").

## C. Did you run computational experiments?

**Yes.**

### C1. Did you report the number of parameters, the total computational budget and the computing infrastructure?

**Partly. Section: §6 (first paragraph)**: free hosted models (gemini-3.5-flash-lite,
gemini-3.1-flash-lite) and one CPU laptop with 8 GB of memory.

**TODO:**
- Parameter counts of the hosted models are not published; say so. MiniLM-L6 models are
  small public models; give their size from the model cards if they are used in a reported
  result.
- **Total budget:** add the total number of model calls and tokens per system and room
  (the run logs in `eval/runs/` record calls and tokens per question;
  `scripts/cost_curves.py --runs-only` writes the per-question means to `cost_runs.dat`,
  which times the question counts give the totals) and the money spent (free tier so far;
  any paid baseline runs to be added).
- RQ4 already reports calls per question for closure; the cost curves over alpha are a
  `\pending` mark in §6.4.

### C2. Did you discuss the experimental setup, including hyperparameter search and best-found values?

**Partly. Sections: §4.2** (alpha levels, split-conformal budget, canary kinds), **§6.1**
(300 canaries per room), **Table `tab:ablation`** (oracle qualifier for the structural
ablations).

**TODO:** add a settings table (appendix). The values in the code at the time of writing:

| Setting | Value | Where in the code |
|---|---|---|
| benchmark seed | 7 | `longbench.py`, `certify/traps.py` |
| calibration seed, canaries | 0, 300 per room, planted 50 at a time | `certify/canaries.py` (`calibrate`, `BATCH`) |
| alpha | 0.90, 0.95, 0.98 (service default 0.98) | `certify/canaries.py` `ALPHAS`, `certify/plan.py` |
| canary query share, minimum class size | 10% of content words; 30 canaries | `certify/canaries.py` |
| closure rounds, items | at most 4 rounds, 40 items | `certify/closure.py` |
| sweep | 12 candidates per kind and seed, 24 per qualifier call, 96 per closure | `certify/closure.py` |
| cue target window | 90 characters | `certify/qualifiers.py` |
| traps per contract | at most 12 in `traps2` (data card) | `certify/traps.py` |
| model sampling | provider defaults (no temperature set) | `answer.py` |

Say that **no hyperparameter search** was run on the test questions: these values were set
while building the system, partly on the same benchmark (a limitation already stated:
"designed together with the system"). Fix this table before the final runs and do not
change it afterwards.

### C3. Did you report descriptive statistics (error bars, summary statistics), and is it clear whether results are a single run?

**Partly. Sections: §6.1** (Table `tab:rq1`: upper 95% Clopper–Pearson bounds for type
canaries at 8,619 pages), **§6.3** (0 of 30 false certificates, 95% upper bound 10%).

**TODO:**
- 95% intervals for every rate (Clopper–Pearson; bootstrap otherwise), as the plan
  requires (`REQUIREMENTS_COMPLETE_OR_SILENT.md` §5.6). Table `tab:rq2` and the ablation
  table have none yet.
- State that each model-judged number is **one run** at provider-default sampling, one
  benchmark seed; report repeat runs if the budget allows.
- `traps2` false-certificate rate with intervals is a `\pending` mark in §6.3.

### C4. If you used existing packages, did you report the implementation, model and parameter settings?

**Partly. Section: §4** (BM25 gate, `robertson2009bm25`).

**TODO:** list in the appendix: Python 3.11; numpy, scipy, scikit-learn; PyMuPDF and
python-docx for document loading; sentence-transformers with all-MiniLM-L6-v2 and
`cross-encoder/ms-marco-MiniLM-L-6-v2` (gate study and reranker baseline only); the BM25
parameters used by `index.BM25`; versions from the environment of the final runs.

## D. Did you use human annotators or research with human subjects?

**Not yet; planned.** Two annotators (law students preferred; not yet recruited) are to
rate:
- `docs/qualifier_check_sheet.md`: 54 qualifier-graph links from the contracts S room, each
  rated OK / WRONG / UNSURE (precision of the qualifier graph);
- `docs/fact_check_sheet.md`: a pilot spot check of model-written key facts against their
  cited source sentences (yes / partly / no);
- and, per the plan (`REQUIREMENTS_COMPLETE_OR_SILENT.md` §5.5, H1), correctness and
  completeness of 50–100 answers, with Cohen's kappa and agreement with the model judge.

If the paper is submitted before this is done, answer **No** to D and remove any human
evaluation claim. If the authors themselves rate the sheets, say so: the D items still
apply in part.

### D1. Did you report the full text of instructions given to participants?

**TODO.** The instructions are the header paragraphs of the two check sheets (short; they
define each rating). Put them, with an example row, in an appendix. No risks to annotators
are expected (public contracts and novels); say so.

### D2. Did you report how participants were recruited and paid, and whether pay is adequate?

**TODO.** Not decided. Record: who (e.g. law students at the authors' institution), how
recruited, hours per sheet, pay per hour and how it compares with the local minimum wage or
student assistant rates. Omit the institution name in the review version.

### D3. Did you discuss whether and how consent was obtained?

**TODO.** For annotators: written consent to take part and to have their ratings released
in aggregate. For the documents: CUAD contracts are public filings and novels are public
domain; no consent from the parties is needed for research use (state as such).

### D4. Was the data collection protocol approved or determined exempt by an ethics review board?

**TODO.** Ask the institution's ethics committee (or the supervisor) whether rating public
documents needs review or is exempt, and record the answer. Do not claim exemption without
it.

### D5. Did you report the basic demographic and geographic characteristics of the annotators?

**TODO.** With two annotators, report only what is useful and not identifying: field
(law / computer science), level (student / graduate), country, and English proficiency.

## E. Did you use AI assistants in your research, coding or writing?

**Yes.**

### E1. If you used AI assistants, did you include information about their use?

**TODO. Section: Ethics Statement** has a `\pending` mark for this. Facts to state:
- An AI coding assistant (Claude Code, Anthropic, with Claude Opus 5.5) was used to write
  and test most of the code, run the offline experiments, and draft documentation and
  parts of the paper text; all 22 commits of the project history carry its co-author line.
  The authors set the research questions and design, reviewed the code and the text, and
  are responsible for both. Every number in the paper comes from logged runs or offline
  scripts in the release.
- **Separately (method, not assistance):** language models are parts of the system and of
  the benchmark build: the hosted models answer, judge sweep candidates and verify
  sentences (§4, §6), and gemini-3.1-flash-lite rewrote CUAD clauses into the `traps2`
  templates (§5). These belong in §4–§6 and B, not only here.

Suggested sentence (to be confirmed by the authors):

> We used an AI coding assistant (Claude Code) to implement and test the system, run the
> offline experiments and draft parts of the text. The authors designed the study, checked
> the code, results and text, and take full responsibility for them. Language models used
> as components of the system or to write benchmark templates are described in §4–§5.

## What to add to the paper (one appendix covers most of it)

1. Ethics Statement: risks (over-trust, confidential documents, uncalibrated absence), the
   AI-assistance statement, personal data in CUAD, intended use of the benchmark.
2. Appendix "Settings": the table under C2, library versions (C4), model versions and run
   dates (B1), totals of calls, tokens and money (C1).
3. Appendix "Data": the data card in short, licences of everything used and released (B2),
   no training split (B6), language and domain (B5).
4. Appendix "Human evaluation" (if done): sheet instructions, recruitment, pay, consent,
   ethics review, annotator description (D1–D5).
5. Intervals on every rate and "single run, one seed" stated (C3).
