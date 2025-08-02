import chromadb
from chromadb import PersistentClient  # ✅ Explicit import of PersistentClient

# Constants
DEFAULT_PERSIST_DIR = "chroma_db"
DEFAULT_COLLECTION_NAME = "doc_chunks"

def get_chroma_client(persist_dir: str = DEFAULT_PERSIST_DIR) -> PersistentClient:
    """
    Initialize and return a Chroma PersistentClient.
    """
    return PersistentClient(path=persist_dir)

def create_or_reset_collection(client: PersistentClient, collection_name: str = DEFAULT_COLLECTION_NAME):
    """
    Create a new Chroma collection after deleting the existing one if it exists.
    """
    existing_collections = [collection.name for collection in client.list_collections()]
    if collection_name in existing_collections:
        client.delete_collection(name=collection_name)

    return client.create_collection(name=collection_name)

def save_chunks_to_chroma(chunks, embeddings, persist_dir=DEFAULT_PERSIST_DIR, collection_name=DEFAULT_COLLECTION_NAME):
    from chromadb.errors import NotFoundError
    client = PersistentClient(path=persist_dir)

    try:
        collection = client.get_collection(name=collection_name)
        # Delete all documents in collection
        all_ids = [d for d in collection.get()['ids']]
        if all_ids:
            collection.delete(ids=all_ids)
    except NotFoundError:
        collection = client.create_collection(name=collection_name)

    # Create unique IDs for each chunk
    ids = [f"chunk_{i}" for i in range(len(chunks))]

    collection.add(
        documents=chunks,
        embeddings=embeddings,
        ids=ids
    )
def load_chroma_collection(
    persist_dir: str = DEFAULT_PERSIST_DIR,
    collection_name: str = DEFAULT_COLLECTION_NAME
):
    """
    Load an existing ChromaDB collection.
    If it doesn't exist, it will be created (empty).
    """
    client = get_chroma_client(persist_dir)
    return client.get_or_create_collection(name=collection_name)
