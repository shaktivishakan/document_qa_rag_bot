from typing import List
from sentence_transformers import SentenceTransformer
from utils.vector_store import load_chroma_collection

# Load same model used in embedding phase
model = SentenceTransformer('all-MiniLM-L6-v2')

def retrieve_top_chunks(query: str, k: int = 5) -> List[str]:
    collection = load_chroma_collection()
    
    # Get embedding for the query
    query_embedding = model.encode([query])[0]  # Single embedding

    # Query ChromaDB for top-k matches
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=k
    )

    return results["documents"][0]  # Returns a list of text chunks
