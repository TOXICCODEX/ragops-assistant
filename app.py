import streamlit as st
from rag import ask

st.set_page_config(page_title="RAGOps", page_icon="🛠️")
st.title("RAGOps: DevOps Troubleshooting Assistant")
st.caption("Answers only from the indexed Kubernetes docs, with sources.")

q = st.text_area("Paste your error or question", height=120)

if st.button("Get answer") and q.strip():
    with st.spinner("Searching docs and generating answer..."):
        answer, sources, dists = ask(q.strip())
    st.markdown(answer)
    if sources:
        st.subheader("Sources")
        for i, (s, d) in enumerate(zip(sources, dists), 1):
            st.write(f"[{i}] `{s}` (distance {d:.2f})")