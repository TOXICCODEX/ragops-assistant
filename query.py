import chromadb
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")
col = chromadb.PersistentClient(path="chroma_db").get_collection("devops_kb")

while True:
    q = input("\nQuestion (blank to quit): ").strip()
    if not q:
        break
    res = col.query(query_embeddings=model.encode([q]).tolist(), n_results=5)
    for d, m, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        print(f"\n[distance {dist:.2f}] {m['source']}\n{d[:300]}...")