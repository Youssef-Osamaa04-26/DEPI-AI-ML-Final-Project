"""Chat UI for the demo. Run: py -m streamlit run dashboard/chat_app.py
Talks to the FastAPI service (POST /ask), so start the API first."""
import os

import requests
import streamlit as st

st.set_page_config(page_title="Support Assistant", page_icon="💬", layout="centered")

with st.sidebar:
    st.header("Settings")
    api_url = st.text_input("API URL", os.getenv("API_URL", "http://127.0.0.1:8000"))
    api_key = st.text_input("API key", os.getenv("API_KEY", "demo-key-123"), type="password")
    use_rag = st.toggle("Use RAG (retrieval)", value=True)
    k = st.slider("Chunks retrieved (k)", 1, 6, 2)
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()
    st.caption("Turn RAG off to see the plain model answer the same question.")

st.title("💬 Customer Support Assistant")
st.caption("Answers come from the support knowledge base, with sources.")

if "messages" not in st.session_state:
    st.session_state.messages = []


def show_sources(sources):
    if not sources:
        return
    if max(x.get('score', 0) for x in sources) < 0.40:
        st.caption('No relevant source found.')
        return
    with st.expander(f"Sources ({len(sources)})"):
        for s in sources:
            st.markdown(f"**{s.get('chunk_id', '?')}** · similarity {s.get('score', 0):.2f}")
            text = s.get("text", "")
            st.caption(text[:400] + ("..." if len(text) > 400 else ""))


for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.write(m["content"])
        if m["role"] == "assistant":
            show_sources(m.get("sources"))
            if m.get("meta"):
                st.caption(m["meta"])

question = st.chat_input("Ask a support question...")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Thinking..."):
                r = requests.post(
                    f"{api_url.rstrip('/')}/ask",
                    json={"question": question, "k": k, "use_rag": use_rag},
                    headers={"X-API-Key": api_key},
                    timeout=120,
                )
            if r.status_code == 401:
                reply = {"answer": "Wrong API key. Check the sidebar.", "sources": []}
            else:
                r.raise_for_status()
                reply = r.json()
        except requests.RequestException as e:
            reply = {"answer": f"Could not reach the API: {e}", "sources": []}
        mode = "RAG" if use_rag else "no retrieval"
        meta = f"{mode} · {reply.get('latency_ms', 0) / 1000:.1f} s" if "latency_ms" in reply else ""
        st.write(reply["answer"])
        show_sources(reply.get("sources"))
        if meta:
            st.caption(meta)
    st.session_state.messages.append(
        {"role": "assistant", "content": reply["answer"], "sources": reply.get("sources"), "meta": meta}
    )
