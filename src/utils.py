from transformers import pipeline

def load_generator():
    return pipeline(
        task="text2text-generation",
        model="google/flan-t5-base",
        device=-1,
        max_new_tokens=200
    )
