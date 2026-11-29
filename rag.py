import os
import sys
import time
import chromadb
from sentence_transformers import SentenceTransformer
from google import genai

MODEL = os.environ.get("GEMINI_MODEL")
if not MODEL:
    sys.exit('Pehle model set kar: $env:GEMINI_MODEL="model-name"')

TOP_K = 5
MAX_DISTANCE = 1.0   # isse bada distance = evidence kamzor = "I don't know"
FALLBACKS = [
    "gemini-3.5-flash", "gemini-3.6-flash", "gemini-3.7-flash",
    "gemini-3.8-flash", "gemini-3.5-flash-lite",
]

embedder = SentenceTransformer("all-MiniLM-L6-v2")
col = chromadb.PersistentClient(path="chroma_db").get_collection("devops_kb")
client = genai.Client()

PROMPT = """You are a DevOps troubleshooting assistant.
Answer ONLY using the numbered context below. Give clear numbered steps.
Cite sources like [1], [2] after the steps that use them.
If the context does not contain the answer, reply exactly:
I don't know based on the available documents.

Context:
{context}

Question: {question}
"""

def generate(prompt):
    """Retry on busy/quota errors, then fall back to other models."""
    models = [MODEL] + [m for m in FALLBACKS if m != MODEL]
    for m in models:
        for attempt in range(3):
            try:
                return client.models.generate_content(model=m, contents=prompt).text
            except Exception as e:
                msg = str(e)
                if any(k in msg for k in ("503", "429", "UNAVAILABLE")):
                    time.sleep(2 * (attempt + 1))
                    continue
                break   # 404 jaisi error: seedha agle model pe
    return "The language model is busy right now. Please try again in a minute."

def ask(question):
    res = col.query(
        query_embeddings=embedder.encode([question]).tolist(),
        n_results=TOP_K,
    )
    docs, metas, dists = res["documents"][0], res["metadatas"][0], res["distances"][0]

    if not docs or dists[0] > MAX_DISTANCE:
        return "I don't know based on the available documents.", [], dists

    context = "\n\n".join(
        f"[{i+1}] ({m['source']})\n{d}"
        for i, (d, m) in enumerate(zip(docs, metas))
    )
    text = generate(PROMPT.format(context=context, question=question))
    return text, [m["source"] for m in metas], dists

if __name__ == "__main__":
    while True:
        q = input("\nQuestion (blank to quit): ").strip()
        if not q:
            break
        answer, sources, dists = ask(q)
        print("\n" + answer)
        if sources:
            print("\nSources:")
            for i, s in enumerate(sources):
                print(f"  [{i+1}] {s}  (distance {dists[i]:.2f})")