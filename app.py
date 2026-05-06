import os
import sys
from ingest import Ingestor
from retriever import Retriever
from gemini_llm import GeminiLLM

def main():
    print("--- Welcome to the AI Digital Twin RAG System ---")
    
    # 1. Ingestion Check
    if not os.path.exists('index.faiss') or not os.path.exists('chunks.json'):
        print("Knowledge base not found. Initializing ingestion...")
        ingestor = Ingestor()
        ingestor.load_documents('data/sample_docs.txt')
        ingestor.create_index()
        ingestor.save()
        print("Ingestion complete.\n")
    
    # 2. Initialize Components
    try:
        retriever = Retriever()
        llm = GeminiLLM()
    except Exception as e:
        print(f"Error initializing system: {e}")
        print("Please ensure you have set the GOOGLE_API_KEY environment variable.")
        sys.exit(1)
    
    print("\nSystem Ready! Type your query below (or 'exit' to quit).")
    
    # 3. CLI Loop
    while True:
        query = input("\nUser: ").strip()
        
        if query.lower() in ['exit', 'quit']:
            print("Goodbye!")
            break
        
        if not query:
            continue
            
        print("Searching and generating answer...")
        
        # Step A: Retrieve Context
        context_chunks = retriever.search(query, k=2)
        
        # Step B: Generate Answer with Gemini
        try:
            answer = llm.generate_answer(query, context_chunks)
            print(f"\nAI Digital Twin: {answer}")
        except Exception as e:
            print(f"Error generating answer: {e}")

if __name__ == "__main__":
    main()
