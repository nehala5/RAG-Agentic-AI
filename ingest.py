import os
import json
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

class Ingestor:
    def __init__(self, model_name='all-MiniLM-L6-v2'):
        """Initialize with a local embedding model."""
        print(f"Loading embedding model: {model_name}...")
        self.model = SentenceTransformer(model_name)
        self.index = None
        self.chunks = []

    def load_documents_from_dir(self, dir_path):
        """Read all text documents from a directory and split into chunks."""
        if not os.path.exists(dir_path):
            print(f"Directory not found: {dir_path}")
            return []
        
        all_chunks = []
        for filename in os.listdir(dir_path):
            if filename.endswith(".txt"):
                file_path = os.path.join(dir_path, filename)
                with open(file_path, 'r', encoding='utf-8') as f:
                    text = f.read()
                
                # Optimized chunking: Split by paragraph, then filter by length
                raw_chunks = text.split('\n\n')
                file_chunks = [c.strip() for c in raw_chunks if len(c.strip()) > 20]
                all_chunks.extend(file_chunks)
        
        self.chunks = all_chunks
        print(f"Loaded {len(self.chunks)} chunks from {dir_path}")
        return self.chunks

    def create_index(self):
        """Generate embeddings and build FAISS index."""
        if not self.chunks:
            print("No chunks to index.")
            return

        print("Generating embeddings...")
        embeddings = self.model.encode(self.chunks)
        embeddings = np.array(embeddings).astype('float32')

        # Dimension of embeddings
        dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dimension)
        self.index.add(embeddings)
        print(f"FAISS index created with {self.index.ntotal} vectors.")

    def save(self, index_path='index.faiss', metadata_path='chunks.json'):
        """Save the index and chunk text to disk."""
        if self.index:
            faiss.write_index(self.index, index_path)
            with open(metadata_path, 'w', encoding='utf-8') as f:
                json.dump(self.chunks, f)
            print(f"Saved index to {index_path} and metadata to {metadata_path}")

if __name__ == "__main__":
    ingestor = Ingestor()
    ingestor.load_documents_from_dir('data')
    ingestor.create_index()
    ingestor.save()
