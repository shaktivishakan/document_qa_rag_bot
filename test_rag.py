from utils.chunk import chunk_pdf
from utils.embedding import get_embeddings
from utils.vector_store import save_chunks_to_chroma, search_chunks
from utils.llm import generate_answer

# Step 1: Load and chunk a PDF
chunks = chunk_pdf("sample.pdf")  # Replace with your actual PDF path

# Step 2: Generate embeddings
embeddings = get_embeddings(chunks)

# Step 3: Save to Chroma
save_chunks_to_chroma(chunks, embeddings)

# Step 4: Ask a question
query = "What is this document about?"

# Step 5: Retrieve relevant chunks
top_chunks = search_chunks(query)

# Step 6: Join top chunks into a single context
context = "\n".join(top_chunks)

# Step 7: Generate answer
answer = generate_answer(query, context)

print("Q:", query)
print("A:", answer)
