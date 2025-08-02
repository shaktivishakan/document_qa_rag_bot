import streamlit as st
from utils.chunk import chunk_pdf
from utils.rag_pipeline import get_answer
from sentence_transformers import SentenceTransformer
import numpy as np
from utils.vector_store import save_chunks_to_chroma
import os

# Initialize the model
@st.cache_resource
def load_embedding_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

model = load_embedding_model()

st.title("🧠 Document QA RAG Bot")

# Check if OpenAI API key is set
if not os.getenv("OPENAI_API_KEY"):
    st.error("⚠️ Please set your OPENAI_API_KEY in the .env file")

# Phase 1 & 2: Upload and store
st.header("📄 Phase 2: Embed and Store with Chroma")
pdf = st.file_uploader("Upload a PDF", type="pdf")

if pdf is not None:
    try:
        # Save uploaded file
        with open("uploaded.pdf", "wb") as f:
            f.write(pdf.read())

        # Process the PDF
        with st.spinner("Processing PDF..."):
            chunks = chunk_pdf("uploaded.pdf")
            
        if not chunks:
            st.error("❌ No content could be extracted from the PDF")
        else:
            st.success(f"✅ PDF loaded and chunked into {len(chunks)} segments.")

            # Create embeddings
            with st.spinner("Creating embeddings..."):
                embeddings = model.encode(chunks).tolist()
            st.success("✅ Embeddings created.")

            # Save to ChromaDB
            with st.spinner("Saving to database..."):
                save_chunks_to_chroma(chunks, embeddings)
            st.success("✅ Chunks + embeddings saved in Chroma DB.")

            # Store in session state that document is processed
            st.session_state.document_processed = True
            
    except Exception as e:
        st.error(f"❌ Error processing PDF: {str(e)}")

# Phase 3: Ask a question
st.header("💬 Phase 3: Ask Questions About the Document")

# Check if document has been processed
if not hasattr(st.session_state, 'document_processed') or not st.session_state.document_processed:
    st.info("📝 Please upload and process a PDF document first.")
else:
    query = st.text_input("Ask a question about the document:")

    if query:
        with st.spinner("Searching for answer..."):
            answer = get_answer(query)
        
        st.write("### 🤖 Answer:")
        if answer.startswith("❌"):
            st.error(answer)
        else:
            st.write(answer)

# Add sidebar with information
with st.sidebar:
    st.header("ℹ️ Information")
    st.write("This RAG bot allows you to:")
    st.write("1. Upload PDF documents")
    st.write("2. Ask questions about the content")
    st.write("3. Get AI-powered answers based on the document")
    
    st.header("🔧 Settings")
    if st.button("Clear Database"):
        try:
            # Clear the document processed state
            if 'document_processed' in st.session_state:
                del st.session_state.document_processed
            st.success("✅ Database cleared. Please upload a new document.")
            st.rerun()
        except Exception as e:
            st.error(f"❌ Error clearing database: {str(e)}")