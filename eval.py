import csv
import time
import chromadb
from sentence_transformers import SentenceTransformer

TOP_K = 5
MAX_DISTANCE = 1.0

model = SentenceTransformer("all-MiniLM-L6-v2")
col = chromadb.PersistentClient(path="chroma_db").get_collection("devops_kb")

rows = []
with open("test_set.csv", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        q, exp = [x.strip() for x in line.split("|")]
        rows.append((q, exp))

in_scope = hits = out_scope = refused = 0
times, report = [], []

for q, exp in rows:
    t = time.time()
    res = col.query(query_embeddings=model.encode([q]).tolist(), n_results=TOP_K)
    times.append(time.time() - t)
    sources = [m["source"] for m in res["metadatas"][0]]
    top = res["distances"][0][0]

    if exp.upper() == "NONE":
        out_scope += 1
        ok = top > MAX_DISTANCE          # refuse karna chahiye
        refused += ok
        kind = "out-of-scope"
    else:
        in_scope += 1
        ok = any(exp.lower() in s.lower() for s in sources)
        hits += ok
        kind = "in-scope"

    report.append([q, kind, exp, f"{top:.2f}", "PASS" if ok else "FAIL"])
    print(f"{'PASS' if ok else 'FAIL'} | {kind:12} | dist {top:.2f} | {q}")

print("\n===== RESULTS =====")
print(f"Questions: {len(rows)}")
print(f"Recall@{TOP_K} (in-scope): {hits}/{in_scope} = {hits/max(in_scope,1):.0%}")
print(f"Correct refusals (out-of-scope): {refused}/{out_scope} = {refused/max(out_scope,1):.0%}")
print(f"Avg retrieval time: {sum(times)/len(times)*1000:.0f} ms")

with open("results.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["question", "type", "expected", "top_distance", "result"])
    w.writerows(report)
print("results.csv saved")