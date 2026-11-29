import time
import streamlit as st
from rag import ask

st.set_page_config(page_title="RAGOps", page_icon="🛠️", layout="centered")

st.markdown("""
<style>
.block-container {padding-top: 2rem; max-width: 820px;}
.hero {padding: 1.2rem 1.5rem; border-radius: 14px; margin-bottom: 1rem;
       background: linear-gradient(135deg, #1f3b73 0%, #0f766e 100%); color: #fff;}
.hero h1 {margin: 0; font-size: 1.9rem; color: #fff;}
.hero p {margin: .35rem 0 .6rem; opacity: .92;}
.badge {display: inline-block; padding: 2px 10px; margin-right: 6px; border-radius: 999px;
        font-size: .75rem; background: rgba(255,255,255,.18);}
.src {font-size: .85rem; padding: 6px 10px; border-radius: 8px; margin-bottom: 6px;
      background: rgba(128,128,128,.12);}
</style>
<div class="hero">
  <h1>🛠️ RAGOps</h1>
  <p>DevOps troubleshooting assistant. Paste an error, get fix steps from the docs.</p>
  <span class="badge">Retrieval-Augmented</span>
  <span class="badge">Sources cited</span>
  <span class="badge">Refuses when unsure</span>
</div>
""", unsafe_allow_html=True)

EXAMPLES = [
    "pod is in CrashLoopBackOff, what should I do?",
    "my init container keeps failing, how do I debug it?",
    "what happens when a pod is terminated?",
    "what is a liveness probe?",
]

with st.sidebar:
    st.header("How it works")
    st.markdown(
        "1. Your question is converted to an embedding\n"
        "2. The 5 closest doc chunks are retrieved from ChromaDB\n"
        "3. Gemini answers **only** from those chunks\n"
        "4. If evidence is weak, it says *I don't know*"
    )
    st.divider()
    st.subheader("Validation (20-question test set)")
    st.metric("Recall@5 (in-scope)", "14 / 14")
    st.metric("Correct refusals", "6 / 6")
    st.metric("Avg retrieval time", "40 ms")
    st.divider()
    st.caption("Answers come only from the indexed Kubernetes docs. "
               "Verify commands before running them in production.")
    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []


def relevance(d):
    if d <= 0.75:
        return "High relevance"
    if d <= 1.0:
        return "Medium relevance"
    return "Low relevance"


def render_sources(sources, dists):
    best = {}
    for s, d in zip(sources, dists):
        name = s.replace("\\", "/").removeprefix("data/")
        if name not in best or d < best[name]:
            best[name] = d
    with st.expander(f"Sources ({len(best)})"):
        for name, d in best.items():
            st.markdown(f"<div class='src'>📄 <code>{name}</code> &nbsp; distance {d:.2f}</div>",
                        unsafe_allow_html=True)


def render_message(m):
    st.markdown(m["content"])
    if m.get("sources"):
        st.caption(f"{relevance(m['dists'][0])}  ·  answered in {m['elapsed']:.1f}s")
        render_sources(m["sources"], m["dists"])
    elif m["role"] == "assistant" and m.get("dists"):
        st.caption(f"No relevant evidence found (closest distance {m['dists'][0]:.2f})")


if not st.session_state.messages:
    st.markdown("**Try an example:**")
    cols = st.columns(2)
    for i, ex in enumerate(EXAMPLES):
        if cols[i % 2].button(ex, key=f"ex{i}", use_container_width=True):
            st.session_state.pending = ex
            st.rerun()

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        render_message(m)

prompt = st.chat_input("Paste an error or ask a Kubernetes question...")
if not prompt and "pending" in st.session_state:
    prompt = st.session_state.pop("pending")

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        with st.spinner("Searching docs and generating answer..."):
            t0 = time.time()
            answer, sources, dists = ask(prompt)
            elapsed = time.time() - t0
        msg = {"role": "assistant", "content": answer, "sources": sources,
               "dists": dists, "elapsed": elapsed}
        render_message(msg)
    st.session_state.messages.append(msg)