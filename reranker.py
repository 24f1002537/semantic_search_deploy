from sentence_transformers import CrossEncoder

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

rerank_model = CrossEncoder(MODEL_NAME)


def rerank(query, candidates):
    pairs = [(query, doc["content"]) for doc in candidates]

    scores = rerank_model.predict(pairs)

    reranked = []

    for doc, score in zip(candidates, scores):
        # Cross-encoder outputs logits, convert to 0-1
        normalized_score = float(1 / (1 + pow(2.718, -score)))

        reranked.append({
            **doc,
            "score": normalized_score
        })

    reranked.sort(key=lambda x: (-x["score"], x["id"]))
    return reranked
