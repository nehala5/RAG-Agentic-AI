import faiss
import json
import numpy as np
from sentence_transformers import SentenceTransformer
from functools import lru_cache

class Retriever:
    def __init__(self, index_path='index.faiss', metadata_path='chunks.json', model_name='all-MiniLM-L6-v2'):
        """Load the FAISS index and metadata."""
        print("Initializing Retriever with optimized backend...")
        self.model = SentenceTransformer(model_name)
        self.index = faiss.read_index(index_path)
        with open(metadata_path, 'r', encoding='utf-8') as f:
            self.chunks = json.load(f)
        self.cache = {} # Simple semantic cache for demonstration

    @lru_cache(maxsize=100)
    def _get_embedding(self, query):
        """Cached embedding generation."""
        return self.model.encode([query])

    def search(self, query, k=3):
        """Search for the top-k most relevant chunks with caching."""
        if query in self.cache:
            print("Cache hit: Returning cached results.")
            return self.cache[query]

        query_embedding = self._get_embedding(query)
        query_embedding = np.array(query_embedding).astype('float32')
        
        distances, indices = self.index.search(query_embedding, k)
        
        results = []
        for idx in indices[0]:
            if idx < len(self.chunks):
                results.append(self.chunks[idx])
        
        # Store in cache
        self.cache[query] = results
        return results

if __name__ == "__main__":
    # Quick test (assuming ingest.py has been run)
    try:
        retriever = Retriever()
        query = "What are the benefits of digital twins?"
        context = retriever.search(query)
        print(f"Query: {query}")
        print("Top results:")
        for i, res in enumerate(context):
            print(f"{i+1}. {res}")
    except Exception as e:
        print(f"Error: {e}. Did you run ingest.py first?")
