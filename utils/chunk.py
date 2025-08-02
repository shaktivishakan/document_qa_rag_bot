from typing import List
from PyPDF2 import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter

def chunk_pdf(pdf_path: str, chunk_size: int = 1000, chunk_overlap: int = 100) -> List[str]:
    """Load a PDF and split it into chunks of text."""
    reader = PdfReader(pdf_path)
    full_text = ""

    for page in reader.pages:
        full_text += page.extract_text() or ""

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )

    chunks = text_splitter.split_text(full_text)
    return chunks
