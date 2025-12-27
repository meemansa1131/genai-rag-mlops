def context_overlap_score(answer, retrieved_chunks):
    context_text = " ".join([c["content"] for c in retrieved_chunks])
    answer_tokens = set(answer.lower().split())
    context_tokens = set(context_text.lower().split())

    if not answer_tokens:
        return 0.0

    return len(answer_tokens & context_tokens) / len(answer_tokens)
