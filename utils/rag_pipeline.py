import os
from openai import OpenAI
from chromadb import PersistentClient
from dotenv import load_dotenv

# Import your utility to load collection
from .vector_store import load_chroma_collection

# Load environment variables from .env
load_dotenv()

# Constants — must match vector_store
DEFAULT_PERSIST_DIR = "chroma_db"
DEFAULT_COLLECTION_NAME = "doc_chunks"

# Set up OpenAI/OpenRouter client
client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url="https://openrouter.ai/api/v1"  # required for OpenRouter
)

# Load Chroma collection (persistent)
collection = load_chroma_collection(
    persist_dir=DEFAULT_PERSIST_DIR,
    collection_name=DEFAULT_COLLECTION_NAME
)

def get_answer(query: str) -> str:
    """Retrieve top-k relevant chunks from Chroma and ask LLM for answer."""
    try:
        # Step 1: Retrieve relevant chunks
        results = collection.query(query_texts=[query], n_results=3)
        retrieved_docs = results['documents'][0]

        # Check if any documents were retrieved
        if not retrieved_docs:
            return "❌ No relevant documents found in the database."

        # Step 2: Prepare context for LLM
        context = "\n\n".join(retrieved_docs)

        prompt = f"""You are a helpful assistant. Based on the context below, answer the question accurately and concisely.

Context:
{context}

Question: {query}

Please provide a clear and informative answer based only on the context provided. If the context doesn't contain enough information to answer the question, please say so."""

        # Step 3: Call the LLM via OpenRouter
        # Using a model that should be available on OpenRouter
        response = client.chat.completions.create(
            model="openai/gpt-3.5-turbo",  # Changed to a more reliable model
            messages=[
                {"role": "system", "content": "You are a helpful assistant that answers questions based on provided context."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.2,
            max_tokens=500
        )

        return response.choices[0].message.content.strip()

    except Exception as e:
        return f"❌ Error during retrieval or generation: {str(e)}"