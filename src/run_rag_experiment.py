import os
import mlflow

from retrieval import retrieve_relevant_chunks
from prompt import build_rag_prompt, PROMPT_VERSION
from metrics import context_overlap_score
from utils import load_generator

# -------------------------
# MLflow config
# -------------------------
os.environ["MLFLOW_TRACKING_URI"] = "file:/app/mlruns"
mlflow.set_experiment("GenAI_RAG_Experiments")

QUERY = "How should metrics be selected for business analysis?"

with mlflow.start_run():
    mlflow.log_param("chunk_size", 120)
    mlflow.log_param("overlap", 30)
    mlflow.log_param("top_k", 2)
    mlflow.log_param("prompt_version", PROMPT_VERSION)
    mlflow.log_param("llm_model", "flan-t5-base")

    generator = load_generator()

    retrieved = retrieve_relevant_chunks(QUERY, top_k=2)
    prompt = build_rag_prompt(QUERY, retrieved)
    response = generator(prompt)[0]["generated_text"]

    score = context_overlap_score(response, retrieved)
    mlflow.log_metric("context_overlap_score", score)

    print("Answer:", response)
    print("Score:", score)
