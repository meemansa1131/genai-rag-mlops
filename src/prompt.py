PROMPT_VERSION = "v1_consulting_simple"

def build_rag_prompt(query, retrieved_chunks):
    context = "\n\n".join([c["content"] for c in retrieved_chunks])
    return f"""
You are a data science consultant.
Use the context below to answer the question.

Context:
{context}

Question:
{query}

Answer:
"""
