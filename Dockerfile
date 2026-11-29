FROM python:3.12-slim
WORKDIR /app

# CPU-only torch: image chhoti rehti hai
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# embedding model pehle se download
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

COPY data ./data
COPY ingest.py rag.py app.py ./
# knowledge base image build ke time hi index ho jata hai
RUN python ingest.py

EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]