import os
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer

MODEL_NAME = "all-MiniLM-L6-v2"
EMBED_CACHE = "embeddings.pkl"

model = SentenceTransformer(MODEL_NAME)


def compute_embeddings(documents):
    texts = [doc["content"] for doc in documents]
    embeddings = model.encode(texts, show_progress_bar=True)

    with open(EMBED_CACHE, "wb") as f:
        pickle.dump(embeddings, f)

    return embeddings


def load_embeddings():
    if os.path.exists(EMBED_CACHE):
        with open(EMBED_CACHE, "rb") as f:
            return pickle.load(f)
    return None


def embed_query(query):
    return model.encode(query)
