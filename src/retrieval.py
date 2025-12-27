import os
import faiss
from sentence_transformers import SentenceTransformer

# =========================
# Configuration
# =========================
DOCUMENTS_PATH = "data/document"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

CHUNK_SIZE = 120
OVERLAP = 30

# =========================
# Load embedding model (CPU)
# =========================
embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)

# =========================
# Load documents
# =========================
def load_documents():
    documents = []
    for file_name in os.listdir(DOCUMENTS_PATH):
        if file_name.endswith(".txt"):
            file_path = os.path.join(DOCUMENTS_PATH, file_name)
            with open(file_path, "r", encoding="utf-8") as f:
                documents.append(
                    {
                        "source": file_name,
                        "content": f.read()
                    }
                )
    return documents


# =========================
# Chunk documents
# =========================
def chunk_documents(documents, chunk_size=CHUNK_SIZE, overlap=OVERLAP):
    chunks = []

    for doc in documents:
        words = doc["content"].split()
        start = 0

        while start < len(words):
            end = start + chunk_size
            chunk_words = words[start:end]

            chunks.append(
                {
                    "source": doc["source"],
                    "content": " ".join(chunk_words)
                }
            )

            start += chunk_size - overlap

    return chunks


# =========================
# Build FAISS index
# =========================
def build_faiss_index(chunks):
    texts = [c["content"] for c in chunks]
    embeddings = embedding_model.encode(texts)

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)

    return index, chunks


# =========================
# Initialize everything ONCE
# =========================
_documents = load_documents()
_chunked_documents = chunk_documents(_documents)
_faiss_index, _indexed_chunks = build_faiss_index(_chunked_documents)


# =========================
# Retrieval function (used everywhere)
# =========================
def retrieve_relevant_chunks(query, top_k=2):
    query_embedding = embedding_model.encode([query])
    distances, indices = _faiss_index.search(query_embedding, top_k)

    results = []
    for idx in indices[0]:
        results.append(_indexed_chunks[idx])

    return results
