"""Complete or Silent on your own documents: one session per document.

    from gnn_pruner.certify.service import Session
    s = Session("contracts.pdf", llm="gemini:gemini-3.5-flash-lite")   # prepares once, cached
    r = s.ask("What is ACME's maximum liability?")
    print(r["answer"], r["certificate"]["text"])

Preparing a document (done once; cached under ``data/trees``):
parse (PDF / DOCX / HTML / Markdown), summarise chapters (model calls, cached), build the
qualifier graph and reverse index, and calibrate the reading budget with canaries (no model
calls; type canaries from CUAD when the document looks like contracts and CUAD is present).
The calibration is stored next to the tree under the same key
(``data/trees/<name>-<hash>.calibration.v2.json``, see ``upload.py``). Older copies under
``data/sessions/<hash>.calibration.v2.json`` are still read, then copied next to the tree.

Every question is appended to ``data/test_log.jsonl`` (``data/`` is not in git: documents
and questions stay on this machine). The document text is sent to the configured hosted
model provider for summaries and answers; do not use documents you may not share with it.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Dict, Optional

ROOT = Path(__file__).resolve().parents[3]
SESSIONS = ROOT / "data" / "sessions"     # old calibration location: read only, as a fallback
LOG = ROOT / "data" / "test_log.jsonl"
DEFAULT_LLM = "gemini:gemini-3.5-flash-lite"
CALIBRATION_VERSION = "v2"


def _file_hash(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def _looks_like_contracts(tree) -> bool:
    words = " ".join((c.title or "").lower() for c in tree.chapters()[:50])
    return any(w in words for w in ("agreement", "contract", "license", "lease", "amendment", "schedule", "exhibit"))


def downgrade_without_type_canaries(cert, plan, has_type_canaries: bool):
    """A room-wide "not found" for a clause or existence question is uncertified when the
    calibration has no type canaries: fact canaries alone under-state the miss rate for
    clause questions (measured, docs/READINGS.md U4 / RQ1). A named unit read whole is kept."""
    from .certificate import ABSENCE, UNCERTIFIED

    if (cert is not None and cert.kind == ABSENCE and not has_type_canaries and plan is not None
            and plan.question_class in ("clause", "existence") and plan.basis != "named"):
        cert.kind, cert.level = UNCERTIFIED, None
        cert.reasons = ["no type canaries for this document, so the 'not found' guarantee for questions about "
                        "a kind of clause or topic is not calibrated (for contracts: put CUAD v1 at "
                        "data/longbench/raw/CUADv1.json; see docs/TESTING_GUIDE.md)"]
    return cert


class Session:
    def __init__(self, path: str, llm: str = DEFAULT_LLM, provider=None, enrich: bool = True,
                 canaries: int = 300, log: bool = True, progress=print):
        from ..answer import load_provider
        from ..upload import load_calibration, save_calibration, upload
        from ..workers.worker import SentenceIndex
        from . import ReverseIndex, build_qualifier_graph
        from .canaries import calibrate, cuad_type_library

        self.path, self.llm, self.log = str(path), llm, log
        self.provider = provider if provider is not None else load_provider(llm)
        say = progress or (lambda *_: None)
        started = time.perf_counter()
        self.transcribed_pages = 0
        source = self.path
        from ..ingest.transcribe import image_pages, needs_transcription, transcribe_pdf

        if needs_transcription(self.path) and hasattr(self.provider, "transcribe_image"):
            # a scanned / picture PDF: its text layer is nearly empty, so read the pages as images
            self.transcribed_pages = len(image_pages(self.path))
            say(f"{self.transcribed_pages} pages are mostly pictures: reading them with the model "
                f"(one call per page, cached after the first time)…")
            source = str(transcribe_pdf(self.path, self.provider, progress=say))
        say("reading the document (parse + chapter summaries; cached after the first time)…")
        self.tree = upload(source, provider=self.provider, enrich=enrich)
        self.index = SentenceIndex(self.tree)
        from ..tree import guess_kind

        self.kind = getattr(self.tree, "kind", None) or guess_kind(self.tree)
        say("building the qualifier graph and reverse index…")
        self.graph = build_qualifier_graph(self.tree)
        self.reverse = ReverseIndex(self.tree, self.graph)
        # the calibration lives next to the tree (same key); the old data/sessions copy is a fallback
        tree_file = self.tree.root.metadata["cache"]
        legacy = SESSIONS / f"{_file_hash(self.path)}.calibration.{CALIBRATION_VERSION}.json"
        self.calibration = load_calibration(tree_file, CALIBRATION_VERSION, legacy=[legacy],
                                            chapters=len(self.index.chapter_names))
        if self.calibration is None:
            say(f"calibrating the reading budget with {canaries} canaries (no model calls)…")
            library = None
            try:
                if _looks_like_contracts(self.tree):
                    library = cuad_type_library(exclude_titles=[c.title for c in self.tree.chapters()])
            except Exception:       # CUAD not downloaded: fact canaries only
                library = None
            self.calibration = calibrate(self.tree, index=self.index, n=canaries, seed=0, type_library=library)
            save_calibration(self.calibration, tree_file, CALIBRATION_VERSION)
        # "not found" for clause questions is trusted only with type canaries (real clauses from
        # CUAD): with the document's own canaries alone the measured miss rate was far above
        # the stated one (docs/READINGS.md, U4 / RQ1)
        self.has_type_canaries = any("type" in t for t in self.calibration.tables.values())
        if not self.has_type_canaries:
            say("note: no type canaries (CUAD not downloaded or not a contract room); 'not found' "
                "answers to clause questions will be marked uncertified")
        self.prepare_seconds = round(time.perf_counter() - started, 1)
        stats = self.tree.stats()
        self.summary = {"file": Path(self.path).name, "chapters": stats.get("chapters"), "pages": stats.get("pages"),
                        "sentences": stats.get("sentences"), "tokens": stats.get("tokens"),
                        "qualifier_links": len(self.graph.links), "prepare_seconds": self.prepare_seconds,
                        "transcribed_pages": self.transcribed_pages, "kind": self.kind}
        say(f"ready: {self.summary}")

    def _certificate_outside_contracts(self, r):
        """Exceptions, overrides and amendments are a property of legal text. In a book or a
        question bank every passage stands alone, and the closure sweep only finds false
        conflicts, so it is not run: a found answer is quoted but not certified complete. A
        "not found" keeps its calibrated absence certificate (canaries work on any text)."""
        from .certificate import UNCERTIFIED, Certificate, _read, absence_certificate

        if r.answer.abstained and not any(f.role == "answer" for f in r.board.accepted):
            failed = [w.chapter for w in r.reports if w.error]
            return absence_certificate(self.tree, self.calibration, r.reading, r.certified, r.opened,
                                       budget_reached=r.board.status == "budget_reached", failed=failed)
        return Certificate(UNCERTIFIED, read=_read(self.tree, r.opened),
                           reasons=[f"this looks like a {self.kind}, not a contract or regulation: the answer is "
                                    f"quoted from the text, but completeness (exceptions, overrides, amendments) "
                                    f"is certified only for legal documents"])

    def ask(self, question: str, alpha: float = 0.98, max_calls: int = 60) -> Dict:
        from ..workers import ask

        started = time.perf_counter()
        legal = self.kind == "contract"
        r = ask(self.tree, question, self.provider, index=self.index, certify=legal, calibration=self.calibration,
                alpha=alpha, qualifier_graph=self.graph, reverse_index=self.reverse, max_calls=max_calls,
                used_definitions_only=True, stay_in_named=True,
                scoped_references=True)
        if not legal:
            r.certificate = self._certificate_outside_contracts(r)
        cert = downgrade_without_type_canaries(r.certificate, r.reading, self.has_type_canaries)
        pack = r.pack
        quotes = [{"label": i.label, "role": i.role, "where": i.section_path, "page": i.page, "text": i.text}
                  for i in pack.items]
        out = {
            "question": question, "answer": r.answer.answer, "abstained": r.answer.abstained,
            "cited": r.answer.cited, "quotes": quotes,
            "certificate": {"kind": cert.kind if cert else None, "text": cert.text() if cert else "",
                            "reasons": cert.reasons if cert else [], "level": cert.level if cert else None,
                            "read": cert.read if cert else {}},
            "superseded": [{"where": " / ".join(self.tree.path(x.item.passage)), "by": x.by}
                           for x in (r.ordering.superseded() if r.ordering else [])],
            "calls": r.calls, "input_tokens": r.input_tokens, "output_tokens": r.output_tokens,
            "seconds": round(time.perf_counter() - started, 1), "alpha": alpha,
            "chapters_read": len(r.opened), "model": self.llm,
        }
        if self.log:
            LOG.parent.mkdir(parents=True, exist_ok=True)
            with LOG.open("a") as f:
                f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "file": self.summary["file"],
                                    **{k: out[k] for k in ("question", "answer", "abstained", "calls", "seconds",
                                                           "chapters_read", "model")},
                                    "certificate": out["certificate"]["kind"],
                                    "reasons": out["certificate"]["reasons"]}, ensure_ascii=False) + "\n")
        return out


def render(result: Dict, width: int = 100) -> str:
    """Plain-text rendering for the terminal."""
    import textwrap

    lines = ["", "ANSWER", textwrap.fill(result["answer"], width), "", "EVIDENCE"]
    for q in result["quotes"]:
        where = q["where"] + (f", p. {q['page']}" if q.get("page") else "")
        lines.append(f"[{q['label']}] ({q['role']}) {where}")
        lines.append(textwrap.indent(textwrap.fill(q["text"], width - 4), "    "))
    if result["superseded"]:
        lines += ["", "SUPERSEDED (kept, not the governing text)"] + [f"  {s['where']}" for s in result["superseded"]]
    lines += ["", "CERTIFICATE", textwrap.fill(result["certificate"]["text"], width), "",
              f"{result['calls']} model calls, {result['seconds']} s, {result['chapters_read']} chapters read"]
    return "\n".join(lines)
