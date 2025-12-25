"""
📄 PDF Ingestion Pipeline
==========================
Extracts text from PDF, creates embeddings, and stores in FAISS vector database.
"""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import fitz  # PyMuPDF
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.docstore.document import Document

from src.config import Config
from src.embeddings import JinaEmbeddings


def fix_arabic_text(text: str) -> str:
    """
    Fix reversed Arabic text from PDF extraction.
    
    Args:
        text: Raw text from PDF
        
    Returns:
        Corrected Arabic text
    """
    lines = []
    for line in text.split('\n'):
        has_arabic = any('\u0600' <= char <= '\u06FF' for char in line)
        lines.append(line[::-1] if has_arabic else line)
    return '\n'.join(lines)


def extract_documents(pdf_path: Path) -> list[Document]:
    """
    Extract text from PDF file.
    
    Args:
        pdf_path: Path to PDF file
        
    Returns:
        List of Document objects with page content and metadata
    """
    doc = fitz.open(str(pdf_path))
    documents = []
    
    for page_num in range(len(doc)):
        page = doc.load_page(page_num)
        text = fix_arabic_text(page.get_text())
        documents.append(Document(
            page_content=text,
            metadata={"page": page_num + 1, "source": pdf_path.name}
        ))
    
    doc.close()
    return documents


def create_vector_database(
    documents: list[Document],
    embeddings: JinaEmbeddings,
    chunk_size: int,
    chunk_overlap: int,
    save_path: Path
) -> None:
    """
    Split documents and create FAISS vector database.
    
    Args:
        documents: List of Document objects
        embeddings: Embedding model
        chunk_size: Size of text chunks
        chunk_overlap: Overlap between chunks
        save_path: Path to save vector database
    """
    # Split into chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    texts = splitter.split_documents(documents)
    print(f"   ✓ Created {len(texts)} chunks")
    
    # Create embeddings in batches
    db = None
    batch_size = 10
    total_batches = (len(texts) - 1) // batch_size + 1
    
    for i in range(0, len(texts), batch_size):
        batch_num = i // batch_size + 1
        print(f"   📊 Embedding batch {batch_num}/{total_batches}")
        
        batch = texts[i:i + batch_size]
        batch_db = FAISS.from_documents(batch, embeddings)
        
        if db is None:
            db = batch_db
        else:
            db.merge_from(batch_db)
    
    # Save database
    save_path.parent.mkdir(parents=True, exist_ok=True)
    db.save_local(str(save_path))


def main():
    """Main ingestion pipeline."""
    print("=" * 60)
    print("  🚦 Traffic Law PDF Ingestion")
    print("  📊 Embeddings: Jina AI")
    print("=" * 60)
    
    # Load config
    config = Config()
    
    # Validate config
    missing = config.validate()
    if "JINA_API_KEY" in missing:
        print("\n❌ Error: JINA_API_KEY not found in .env file")
        return
    
    # Check PDF exists
    pdf_path = config.RAW_DATA_DIR / "traffic_law.pdf"
    if not pdf_path.exists():
        print(f"\n❌ Error: PDF not found at {pdf_path}")
        return
    
    print(f"\n📄 Processing: {pdf_path.name}")
    
    # Extract documents
    print("\n1️⃣ Extracting text from PDF...")
    documents = extract_documents(pdf_path)
    print(f"   ✓ Extracted {len(documents)} pages")
    
    # Create embeddings
    print("\n2️⃣ Creating embeddings...")
    embeddings = JinaEmbeddings(
        api_key=config.JINA_API_KEY,
        model=config.MODEL_EMBEDDING
    )
    
    # Create vector database
    print("\n3️⃣ Building vector database...")
    create_vector_database(
        documents=documents,
        embeddings=embeddings,
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        save_path=config.VECTOR_DB_PATH
    )
    
    print(f"\n✅ Success! Database saved to: {config.VECTOR_DB_PATH}")
    print("=" * 60)


if __name__ == "__main__":
    main()
