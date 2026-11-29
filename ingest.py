import glob
import chromadb
from sentence_transformers import SentenceTransformer

CHUNK_WORDS, OVERLAP = 250, 50

model = SentenceTransformer("all-MiniLM-L6-v2")
col = chromadb.PersistentClient(path="chroma_db").get_or_create_collection("devops_kb")

def chunk(text):
    words = text.split()
    step = CHUNK_WORDS - OVERLAP
    for i in range(0, len(words), step):
        piece = words[i:i + CHUNK_WORDS]
        if len(piece) > 30:
            yield " ".join(piece)

files = glob.glob("data/**/*.md", recursive=True) + glob.glob("data/**/*.txt", recursive=True)
ids, docs, metas = [], [], []
for f in files:
    text = open(f, encoding="utf-8", errors="ignore").read()
    for n, c in enumerate(chunk(text)):
        ids.append(f"{f}::{n}")
        docs.append(c)
        metas.append({"source": f})

embs = model.encode(docs, show_progress_bar=True).tolist()
for i in range(0, len(ids), 500):
    col.upsert(ids=ids[i:i+500], documents=docs[i:i+500],
               embeddings=embs[i:i+500], metadatas=metas[i:i+500])
print(len(files), "files,", len(ids), "chunks indexed")