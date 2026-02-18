import numpy as np
import faiss


class VectorStore:
    def __init__(self, embeddings):
        self.embeddings = np.array(embeddings).astype("float32")

        # Normalize for cosine similarity
        faiss.normalize_L2(self.embeddings)

        dim = self.embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(self.embeddings)

    def search(self, query_embedding, k=6):
        query = np.array([query_embedding]).astype("float32")
        faiss.normalize_L2(query)

        scores, indices = self.index.search(query, k)

        normalized_scores = (scores[0] + 1) / 2
        return list(zip(indices[0], normalized_scores))
