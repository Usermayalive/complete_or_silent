"""Scanned or image-heavy PDFs: read the pages with a vision model, once.

Many real PDFs (question banks, scanned contracts) carry their text as pictures: the text
layer holds only headers and links. Such a document parses to almost nothing, and every
answer becomes "the document does not say".

``image_pages`` finds pages whose pictures cover a large share of the page, or which have
pictures and almost no text. ``transcribe_pdf`` sends each such page to the model as an
image (one call per page) and keeps the text layer of the other pages. The result is one
Markdown file, cached next to the upload; progress is saved after every page, so a run
stopped by a quota resumes where it stopped.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Callable, List, Optional

IMAGE_SHARE = 0.30          # pictures cover at least this share of the page area
MIN_TEXT_CHARS = 200        # or: the page has pictures and less text than this
DPI = 150

PROMPT = (
    "Transcribe this page exactly into Markdown.\n"
    "- Keep question numbers, option letters and every printed word, in reading order.\n"
    "- Write mathematics in LaTeX between $...$.\n"
    "- Use '## ' for section titles printed on the page (for example a topic name).\n"
    "- For a diagram or picture, write one line: [Figure: short description of what it shows].\n"
    "- Leave out page headers, footers, logos and page numbers.\n"
    "- Do not solve, explain or add anything. If the page is blank, reply with nothing."
)


def _image_share(page) -> float:
    area = abs(page.rect) or 1.0
    covered = 0.0
    for info in page.get_image_info():
        x0, y0, x1, y1 = info["bbox"]
        covered += max(0.0, x1 - x0) * max(0.0, y1 - y0)
    return min(1.0, covered / area)


def image_pages(path: str) -> List[int]:
    """0-based numbers of the pages whose content is mostly pictures."""
    import pymupdf

    out = []
    with pymupdf.open(path) as doc:
        for i, page in enumerate(doc):
            text = len(page.get_text("text").strip())
            share = _image_share(page)
            if share >= IMAGE_SHARE or (share > 0 and text < MIN_TEXT_CHARS):
                out.append(i)
    return out


def needs_transcription(path: str, min_share: float = 0.3) -> bool:
    """A PDF where at least ``min_share`` of the pages are mostly pictures."""
    if not str(path).lower().endswith(".pdf"):
        return False
    import pymupdf

    with pymupdf.open(path) as doc:
        n = len(doc)
    return n > 0 and len(image_pages(path)) / n >= min_share


def transcribed_path(path: str, model: str) -> Path:
    h = hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]
    tag = model.replace(":", "-").replace("/", "-")
    return Path(path).with_name(f"{Path(path).stem}.{h}.{tag}.transcribed.md")


def transcribe_pdf(path: str, provider, out: Optional[Path] = None,
                   progress: Optional[Callable[[str], None]] = None) -> Path:
    """Write (or reuse) a Markdown version of ``path`` with picture pages transcribed."""
    import pymupdf

    say = progress or (lambda *_: None)
    out = Path(out) if out else transcribed_path(path, getattr(provider, "name", "model"))
    if out.exists():
        return out
    if not hasattr(provider, "transcribe_image"):
        raise ValueError(f"{getattr(provider, 'name', provider)} cannot read page images; use a gemini: or openai: model")
    partial = out.with_suffix(".partial.json")
    done = json.loads(partial.read_text()) if partial.exists() else {}
    pictures = set(image_pages(path))
    with pymupdf.open(path) as doc:
        for i, page in enumerate(doc):
            key = str(i)
            if key in done:
                continue
            if i in pictures:
                say(f"reading page {i + 1} of {len(doc)} as an image…")
                png = page.get_pixmap(dpi=DPI).tobytes("png")
                done[key] = (provider.transcribe_image(PROMPT, png).text or "").strip()
            else:
                done[key] = page.get_text("text").strip()
            partial.write_text(json.dumps(done))
        n = len(doc)
    title = Path(path).stem
    body = "\n\n".join(done[str(i)] for i in range(n) if done.get(str(i)))
    out.write_text(f"# {title}\n\n{body}\n")
    partial.unlink(missing_ok=True)
    return out
