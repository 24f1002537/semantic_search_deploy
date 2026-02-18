import json
import time
from flask import Flask, request, jsonify

from embedder import compute_embeddings, load_embeddings, embed_query
from vector_store import VectorStore
from reranker import rerank

app = Flask(__name__)

with open("documents.json", "r") as f:
    documents = json.load(f)

embeddings = load_embeddings()
if embeddings is None:
    embeddings = compute_embeddings(documents)

vector_store = VectorStore(embeddings)


@app.route("/search", methods=["POST"])
def search():
    start_time = time.time()

    data = request.json
    query = data.get("query", "")
    k = min(data.get("k", 6), len(documents))
    rerank_flag = data.get("rerank", True)
    rerank_k = min(data.get("rerankK", 4), k)

    if not query.strip():
        return jsonify({
            "results": [],
            "reranked": False,
            "metrics": {
                "latency": 0,
                "totalDocs": len(documents)
            }
        })

    query_embedding = embed_query(query)
    results = vector_store.search(query_embedding, k)

    candidates = []
    for idx, score in results:
        doc = documents[idx]
        candidates.append({
            "id": doc["id"],
            "content": doc["content"],
            "metadata": doc["metadata"],
            "score": float(score)
        })

    reranked = False

    if rerank_flag:
        candidates = rerank(query, candidates)[:rerank_k]
        reranked = True
    else:
        candidates.sort(key=lambda x: (-x["score"], x["id"]))

    latency = int((time.time() - start_time) * 1000)

    return jsonify({
        "results": candidates,
        "reranked": reranked,
        "metrics": {
            "latency": latency,
            "totalDocs": len(documents)
        }
    })


if __name__ == "__main__":
    app.run(debug=True)
