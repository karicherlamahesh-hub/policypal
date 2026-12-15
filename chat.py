"""PolicyPal chat screen (opened through app.py)."""

import os

import streamlit as st

from policypal import config
from policypal.assistant import PolicyAssistant, Turn
from policypal.logger import answers_today, log_event
from policypal.parsing import load_all
from policypal.search import FastEmbedder, PolicyIndex


EXAMPLES = [
    "I joined 2 weeks ago. Can I take leave for Sankranti?",
    "My laptop fell and the screen cracked. What should I do?",
    "Can I paste a client's CV into my personal ChatGPT?",
    "How long do I get to draft an NIW petition letter?",
    "A client asked if they can travel while their I-140 is pending. What do I say?",
]


@st.cache_resource(show_spinner="Loading PolicyPal's search models (the first time takes a few minutes)...")
def load_engine():
    """Loaded once and shared by every browser tab."""
    index = PolicyIndex(FastEmbedder())
    if not index.is_ready():
        index.rebuild(load_all())
    return index, PolicyAssistant(index)


def show_sources(hits, redacted_summary=None, timing=None):
    if redacted_summary:
        st.caption(f"🔒 Hidden for privacy before sending: {redacted_summary}")
    if hits:
        with st.expander(f"📄 Sources checked ({len(hits)})"):
            for i, h in enumerate(hits, start=1):
                st.markdown(f"**{i}. {h['label']}**  \n"
                            f"{h['policy_title']} · page {h['page']} · relevance {h['score']:.2f}")
                st.text(h["text"])
    if timing:
        st.caption(timing)


# ------------------------------------------------------------ checks
if not os.getenv("ANTHROPIC_API_KEY"):
    st.error("No Claude API key found. In GitHub Codespaces, add the `ANTHROPIC_API_KEY` secret "
             "(see README) and rebuild the codespace. On your own computer, copy `.env.example` to "
             "`.env`, paste your key after `ANTHROPIC_API_KEY=`, save the file and restart the app.")
    st.stop()

try:
    index, assistant = load_engine()
except RuntimeError as exc:
    st.error(f"Couldn't open the search index: {exc}\n\nIs `python ingest.py` still running in another window?")
    st.stop()

# ------------------------------------------------------------ sidebar
with st.sidebar:
    st.title(f"💬 {config.BOT_NAME}")
    st.caption(f"Internal policy assistant for {config.COMPANY_NAME} (fictional company)")
    role = st.selectbox("I am a...", list(config.ROLE_ACCESS),
                        index=list(config.ROLE_ACCESS).index(config.DEFAULT_ROLE),
                        help="Each role can search a different set of policies.")
    allowed = config.ROLE_ACCESS[role]
    st.caption("Can search: " + ("all policies" if "*" in allowed else ", ".join(allowed)))
    st.divider()
    st.caption(f"Index: {index.count()} chunks · Model: {config.CLAUDE_MODEL}")
    if st.button("🗑️ Clear chat", width="stretch"):
        st.session_state.messages = []
        st.rerun()
    if role == "HR / Admin":
        if st.button("🔄 Rebuild index from PDFs", width="stretch",
                     help="Use this after adding or changing a PDF in data/policies."):
            with st.spinner("Re-reading the PDFs..."):
                try:
                    n = index.rebuild(load_all())
                    st.success(f"Rebuilt: {n} chunks.")
                except (FileNotFoundError, ValueError) as exc:
                    st.error(str(exc))

# ------------------------------------------------------------ chat
st.title(f"Hi, I'm {config.BOT_NAME} 👋")
st.write("Ask me about leave, holidays, IT help, data security, case workflow or drafting standards. "
         "I answer only from the company policies and show you where each answer comes from.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for i, msg in enumerate(st.session_state.messages):
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            show_sources(msg.get("sources"), msg.get("redacted"), msg.get("timing"))
            if msg.get("question_id"):
                rating = st.feedback("thumbs", key=f"fb_{msg['question_id']}")
                if rating is not None and not msg.get("rated"):
                    msg["rated"] = True
                    log_event("feedback", {"question_id": msg["question_id"],
                                           "helpful": rating == 1})
                    st.toast("Thanks for the feedback!")

question = st.chat_input("Type your question...")
if not st.session_state.messages and not question:
    st.write("**Try one of these:**")
    for example in EXAMPLES:
        if st.button(example, width="stretch"):
            question = example

limit = config.daily_question_limit()
if question and limit and answers_today() >= limit:
    st.warning("PolicyPal has reached today's question limit for this demo. Please come back tomorrow.")
    question = None

if question:
    # Failed turns are shown on screen but not sent to Claude again.
    history = [Turn(m["role"], m["content"]) for m in st.session_state.messages if not m.get("failed")]
    trace, stream = assistant.answer(question, history, role=role)

    # Show the privacy-filtered version so the user sees what was sent.
    shown_question = trace.question
    user_msg = {"role": "user", "content": shown_question}
    st.session_state.messages.append(user_msg)
    with st.chat_message("user"):
        st.markdown(shown_question)

    with st.chat_message("assistant"):
        with st.spinner("Searching the policies..."):
            first = next(stream, "")

        def rest():
            yield first
            yield from stream

        answer = st.write_stream(rest())
        sources = [{"label": h.label, "policy_title": h.policy_title, "page": h.page,
                    "score": h.rerank_score, "text": h.text} for h in trace.hits]
        timing = (f"⏱️ {trace.total_seconds:.1f}s (search {trace.search_seconds:.1f}s)"
                  + (f" · searched for: “{trace.search_query}”" if trace.search_query != trace.question else ""))
        redacted = trace.redaction.summary() if trace.redaction.changed else None
        show_sources(sources, redacted, timing)

    st.session_state.messages.append({
        "role": "assistant", "content": trace.answer or answer,
        "sources": sources, "redacted": redacted, "timing": timing,
        "question_id": None if trace.error else trace.question_id,
        "failed": bool(trace.error),
    })
    user_msg["failed"] = bool(trace.error)
    st.rerun()
