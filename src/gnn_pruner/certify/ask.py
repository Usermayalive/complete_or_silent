"""Ask questions about your own document, with a certificate for every answer.

    python -m gnn_pruner.certify.ask contracts.pdf "What is ACME's maximum liability?"
    python -m gnn_pruner.certify.ask contracts.pdf            # interactive: one question per line
    python -m gnn_pruner.certify.ask contracts.pdf "…" --json  # machine-readable

Needs GEMINI_API_KEY in the environment (or --llm claude:<model> / openai:<model> with
their keys). The first run on a document prepares it (a few minutes for a few hundred
pages); later runs reuse the cache. Every question is logged to data/test_log.jsonl.
"""

from __future__ import annotations

import argparse
import json
import sys

from .service import DEFAULT_LLM, Session, render


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("file")
    parser.add_argument("question", nargs="?")
    parser.add_argument("--llm", default=DEFAULT_LLM)
    parser.add_argument("--alpha", type=float, default=0.98, choices=[0.9, 0.95, 0.98])
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--no-log", action="store_true")
    args = parser.parse_args(argv)
    say = (lambda *a: print(*a, file=sys.stderr)) if args.json else print
    session = Session(args.file, llm=args.llm, log=not args.no_log, progress=say)

    def one(q: str) -> None:
        result = session.ask(q, alpha=args.alpha)
        print(json.dumps(result, ensure_ascii=False, indent=1) if args.json else render(result))

    if args.question:
        one(args.question)
        return
    print("\nAsk a question (empty line to quit).")
    while True:
        try:
            q = input("\n? ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q:
            break
        one(q)


if __name__ == "__main__":
    main()
