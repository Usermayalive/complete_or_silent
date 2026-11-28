# Testing guide: Complete or Silent

This guide is for the four student testers. You will ask questions about long documents
and check two things: whether the answers are right, and whether the certificate tells the
truth. Plan on about an hour for setup and your first document.

## 1. Setup (once)

1. **Install uv.** It is the Python tool the scripts use. It installs the right Python and
   the packages on first run.
   - macOS / Linux: `curl -LsSf https://astral.sh/uv/install.sh | sh`
   - Windows: use WSL (Ubuntu) and run the Linux command. The scripts are bash scripts.
   - Check: `uv --version`.
2. **Get the code.** `git clone https://github.com/Usermayalive/complete_or_silent.git`,
   then `cd complete_or_silent`.
3. **Get a Gemini API key** from Google AI Studio (aistudio.google.com, "Get API key").
   The free tier is enough.
4. **Put the key in your shell profile, nowhere else.** Open `~/.zshrc` (macOS) or
   `~/.bashrc` (Linux / WSL) in a text editor and add one line:

   ```
   export GEMINI_API_KEY="your-key-here"
   ```

   Save it and open a new terminal. Check with `echo ${GEMINI_API_KEY:+set}`. It should
   print `set`.

   **Never paste a key into a chat, an issue, a bug report, a screenshot, code, or git.**
   If a key leaks, delete it in AI Studio and make a new one.

## 2. Running it

**The app** (in the browser):

```
scripts/app.sh
```

Then open http://127.0.0.1:8501. The app listens on your own machine only (`127.0.0.1`).
Other computers on your network cannot reach it. Upload a PDF, DOCX, HTML or Markdown file
in the sidebar, then type questions in the box at the bottom.

**The command line** (same engine, easier for bug reports):

```
scripts/ask.sh FILE "question"            # one question
scripts/ask.sh FILE                       # interactive: one question per line, empty line quits
scripts/ask.sh FILE "question" --json     # full machine-readable output (use this in bug reports)
```

Run these from the `complete_or_silent` folder. The script moves into that folder before
it starts, so give `FILE` as a full path (for example `~/Downloads/lease.pdf`) or as a
path inside that folder.

Other options: `--alpha 0.9|0.95|0.98` (certainty for "not found", default 0.98),
`--llm gemini:<model>` (default `gemini:gemini-3.5-flash-lite`), `--no-log`.

**The first time you use a document it is prepared.** It is parsed, each chapter is
summarised (model calls), and the reading budget is calibrated (no model calls). This takes
minutes for a few hundred pages. Everything is cached under `data/trees/`, so later runs
start in seconds.

## 3. Reading an answer

Every answer comes with quotes (where each comes from, with the page when known) and one
of three certificates:

| Certificate | In the app | What it claims |
|---|---|---|
| **COMPLETE** | green | Every provision linked to the answer was read: exceptions, amendments, overrides, definitions. If one changes the answer, it is quoted. Replaced text is listed as "superseded". |
| **NOT FOUND, certified at X%** | blue | The answer is not in the document. The system read part of it and states a measured miss rate and its upper bound, from fake "canary" facts planted in a copy of this document. If the question names one contract, that contract was read whole. |
| **UNCERTIFIED** | orange | The system could not back its answer. **It always lists the reasons.** The answer may still be right, but nothing is promised. |

An honest UNCERTIFIED is a good outcome. A wrong COMPLETE or a wrong NOT FOUND is the
most serious bug you can find.

## 4. Privacy

- The document stays on your machine. Its **text is sent to the model provider** (Google
  for Gemini) for summaries and answers.
- **Use only documents you are allowed to share with that provider.** No personal,
  client or confidential documents. Public contracts (company filings, open licences,
  sample agreements) are fine.
- `data/` is not in git. Uploads (`data/uploads/`), caches, logs and feedback stay on your
  machine until you send them to us.

## 5. Free-tier limits

- About **500 calls per model per day** on the free tier.
- One question costs about **10 to 30 calls** (the most is 60). The call count is shown
  under each answer.
- Preparing a new document also costs calls: about one per 6,000 tokens of text (a few
  pages), done once.
- So plan on roughly **15 to 30 questions a day**. If you see a daily quota error, stop for
  the day. Short waits and retries for per-minute limits happen on their own.

## 6. Contracts and CUAD (type canaries)

For contract documents, "not found" answers to clause questions ("Is there a
non-compete?") are calibrated with real clauses from the CUAD dataset ("type canaries").
Without CUAD on your machine:

- Every other answer and certificate works as normal.
- A room-wide **"not found" for a clause question is marked UNCERTIFIED**, with a reason
  that says so. We measured that the guarantee is not reliable without CUAD.
- The command line prints "note: no type canaries ..." when it opens the document.

To get CUAD: the file needed is `data/longbench/raw/CUADv1.json` (CUAD v1, The Atticus
Project, CC BY 4.0). It is inside `data.zip` in the CUAD GitHub repository
(github.com/TheAtticusProject/cuad). Or ask the team for a copy. `python -m
gnn_pruner.longbench build` then builds the benchmark rooms. You do **not** need that step
for type canaries, only the JSON file.

If you add CUAD after a document was already prepared, delete its old calibration so it
is redone with type canaries: `data/trees/<name>-<hash>.calibration.v2.json` (and any
`data/sessions/*.calibration.v2.json`). The tree cache next to it can stay.

## 7. Logs

- Every question: `data/test_log.jsonl` (question, answer, certificate, reasons, calls,
  time, model).
- Every rating from the app: `data/test_feedback.jsonl`.

Send us both files at the end of each test day.

## 8. Test protocol

Use 2 or 3 long documents, ideally a set of several contracts with amendments or
schedules. For each document, ask about 10 questions, mixing these kinds:

1. **Answer with an exception.** "What is X's maximum liability?" where a later clause says
   "notwithstanding..." or "except for fraud...". A correct COMPLETE answer must mention the
   exception.
2. **Amendment.** A term that an amendment replaced. The answer must give the new value and
   list the old text as superseded.
3. **Not present.** Ask for a clause you have checked is not in the document. Expect NOT
   FOUND or UNCERTIFIED. A made-up answer is a bug.
4. **Named vs room-wide.** Ask the same thing twice: once naming one contract ("Under the
   Supply Agreement between A and B, ...") and once about the whole set ("Which contracts
   have a non-compete?"). A named question must quote only that contract.
5. **Plain fact.** A date, amount or party name, as a baseline.

**Before you ask, find the true answer yourself** (Ctrl-F in the document), so you can rate
honestly.

**How to rate** (radio buttons under each answer in the app; on the command line, write it
in your notes):

- **right:** correct and complete, including any exception or amendment.
- **partly:** correct core, but misses an exception, quotes the wrong place, or adds noise.
- **wrong:** wrong value, made up, or a wrong "not found".

Also note whether the **certificate** was honest. A COMPLETE that missed an exception, or a
certified NOT FOUND for something that is in the document, is the key failure.

## 9. Reporting a bug

Open an issue or message the team with:

1. The **question**, exactly as typed.
2. The **file name** (and where to get the file, if it is public).
3. The **certificate text**, copied in full.
4. The output of `scripts/ask.sh FILE "question" --json > bug.json`, attached. (Progress
   messages go to the terminal, not into the file.) Note that it contains quotes from the
   document.
5. What you expected, and where in the document the true answer is (page or section).

Check that your report contains no API key before you send it.
