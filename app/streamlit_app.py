"""Complete or Silent: local test app.

    PYTHONPATH=src streamlit run app/streamlit_app.py

Upload a PDF / DOCX / HTML / Markdown document, ask questions, and see each answer with its
quotes and certificate. Runs on this machine; the document text is sent to the configured
model provider (Gemini by default). Every question is logged to data/test_log.jsonl.
"""

from pathlib import Path

import streamlit as st

from gnn_pruner.certify.service import DEFAULT_LLM, ROOT, Session

UPLOADS = ROOT / "data" / "uploads"
BADGE = {"closure": ("COMPLETE", "green"), "absence": ("NOT FOUND, certified", "blue"),
         "uncertified": ("UNCERTIFIED", "orange")}

st.set_page_config(page_title="Complete or Silent", layout="wide")
st.title("Complete or Silent")
st.caption("Answers from very long documents, each with a certificate: complete, certified absent, or "
           "uncertified with the reasons. A reading aid, not legal advice.")

with st.sidebar:
    st.header("Document")
    uploaded = st.file_uploader("PDF, DOCX, HTML or Markdown", type=["pdf", "docx", "html", "htm", "md", "txt"])
    llm = st.text_input("Model", DEFAULT_LLM, help="gemini:<model> (GEMINI_API_KEY), claude:<model>, openai:<model>")
    alpha = st.select_slider("Certainty for 'not found'", options=[0.90, 0.95, 0.98], value=0.98)
    st.markdown("**Privacy:** the document stays on this machine, but its text is sent to the model "
                "provider. Use only documents you may share with it.")


@st.cache_resource(show_spinner=False)
def open_session(path: str, model: str) -> Session:
    return Session(path, llm=model, progress=None)


if uploaded is None:
    st.info("Upload a document to start. The first time, it is read and summarised (a few minutes for a few "
            "hundred pages); after that it is cached.")
    st.stop()

UPLOADS.mkdir(parents=True, exist_ok=True)
path = UPLOADS / uploaded.name
if not path.exists() or path.stat().st_size != uploaded.size:
    path.write_bytes(uploaded.getbuffer())

with st.spinner("Preparing the document (cached after the first time)…"):
    session = open_session(str(path), llm)
s = session.summary
st.sidebar.success(f"{s['file']}: {s['chapters']} chapters, {s['tokens']:,} tokens, "
                   f"{s['qualifier_links']} qualifier links")
if s.get("transcribed_pages"):
    st.sidebar.info(f"{s['transcribed_pages']} pages were pictures and were read by the model.")
if s.get("pages") and s.get("tokens", 0) < 60 * s["pages"]:
    st.sidebar.warning("Very little text was found for the number of pages. If the PDF is scanned, "
                       "answers will say the document does not say. Try a text PDF or DOCX.")

if "history" not in st.session_state:
    st.session_state.history = []

question = st.chat_input("Ask a question about the document")
if question:
    with st.spinner("Reading the relevant chapters, checking exceptions and amendments…"):
        st.session_state.history.append(session.ask(question, alpha=alpha))

for r in reversed(st.session_state.history):
    with st.chat_message("user"):
        st.write(r["question"])
    with st.chat_message("assistant"):
        st.write(r["answer"])
        label, color = BADGE.get(r["certificate"]["kind"], ("UNCERTIFIED", "orange"))
        text = r["certificate"]["text"]
        for prefix in ("UNCERTIFIED:", "COMPLETE:", "NOT FOUND,"):   # the badge already says it
            if text.startswith(prefix):
                text = text[len(prefix):].strip(" ,")
                break
        st.markdown(f":{color}[**{label}**] — {text}")
        with st.expander(f"Evidence ({len(r['quotes'])} quotes) · {r['calls']} model calls · {r['seconds']} s"):
            for q in r["quotes"]:
                where = q["where"] + (f", p. {q['page']}" if q.get("page") else "")
                st.markdown(f"**[{q['label']}] {q['role']}** · {where}")
                st.write(q["text"])
            if r["superseded"]:
                st.markdown("**Superseded (kept, not the governing text):** " +
                            "; ".join(x["where"] for x in r["superseded"]))
        feedback = st.radio("Was this answer right?", ["not rated", "right", "partly", "wrong"], horizontal=True,
                            key=f"fb{id(r)}", index=0)
        if feedback != "not rated":
            log = ROOT / "data" / "test_feedback.jsonl"
            import json
            with log.open("a") as f:
                f.write(json.dumps({"file": s["file"], "question": r["question"], "rating": feedback,
                                    "certificate": r["certificate"]["kind"]}) + "\n")
