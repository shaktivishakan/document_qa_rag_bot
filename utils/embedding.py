import os
from typing import List

from dotenv import load_dotenv
load_dotenv()  # ✅ This will load .env values into os.environ
from openai import OpenAI
client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
)


from sentence_transformers import SentenceTransformer

model = SentenceTransformer('all-MiniLM-L6-v2')  # Light, fast, and powerful

def get_embeddings(texts: List[str]) -> List[List[float]]:
    """Get embeddings using SentenceTransformer (local)."""
    embeddings = model.encode(texts, convert_to_numpy=True)
    return embeddings.tolist()
