"""
app.py
Streamlit UI for the HR Policy Assistant. Uses the functions and settings from ask.py.
Run: streamlit run app.py
"""

import os
import streamlit as st

import ask  # our ask.py

st.set_page_config(page_title="HR Policy Assistant", page_icon="💼")


# ---------------- Load once (cached across reruns) ----------------
@st.cache_resource
def load_resources():
    embeddings, db = ask.load_db()
    client = ask.make_client()
    return embeddings, db, client


def show_chunks(results, threshold):
    with st.expander("Retrieved chunks and scores"):
        st.caption(f"Lower score = more similar. Chunks with score ≤ {threshold} are sent to the model.")
        for doc, score in results:
            mark = "✅ kept" if score <= threshold else "❌ dropped"
            text = doc.page_content
            st.markdown(f"**{doc.metadata['source']}**, page {doc.metadata['page']} | "
                        f"score `{score:.4f}` | {mark}")
            st.caption(text[:300] + ("..." if len(text) > 300 else ""))


# ---------------- Checks ----------------
if not os.path.exists(ask.DB_DIR):
    st.error(f"'{ask.DB_DIR}' not found. Run `python ingest.py` first.")
    st.stop()

embeddings, db, client = load_resources()

# ---------------- Sidebar ----------------
with st.sidebar:
    st.header("Settings")
    threshold = st.slider("Max distance", 0.5, 2.0, ask.SCORE_THRESHOLD, 0.05)
    st.caption(f"Top-k: {ask.TOP_K}")
    st.caption(f"Local model (tried first): {ask.OLLAMA_MODEL}")
    st.caption("Gemini fallback: " + (", ".join(ask.GEMINI_MODELS) if client else "off (no GEMINI_API_KEY)"))
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.markdown("**Try asking:**")
    st.caption("How many casual leaves do I get in a year?")
    st.caption("What is the hotel limit in Mumbai?")
    st.caption("Which days are mandatory in office?")

# ---------------- Chat ----------------
st.title("💼 HR Policy Assistant")
st.caption("Ask anything about NovaTech's Leave, Travel and Hybrid Work policies (sample, fictional company).")

if "messages" not in st.session_state:
    st.session_state.messages = []

# Show old messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("results"):
            st.caption(msg["meta"])
            show_chunks(msg["results"], msg["threshold"])

# New question
if question := st.chat_input("Type your question..."):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching policies and thinking..."):
            out = ask.answer_question(db, embeddings, client, question, threshold)
        meta = f"Answered by {out['model']} in {out['seconds']:.1f}s"
        st.markdown(out["answer"])
        st.caption(meta)
        show_chunks(out["results"], threshold)

    st.session_state.messages.append({
        "role": "assistant",
        "content": out["answer"],
        "meta": meta,
        "results": out["results"],
        "threshold": threshold,
    })
