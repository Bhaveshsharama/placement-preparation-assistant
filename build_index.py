import logging
import time
from pathlib import Path
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

def build_index(docs_dir: str = "documents", index_dir: str = "faiss_index"):
    start_time = time.time()
    docs_path = Path(docs_dir)
    
    if not docs_path.exists() or not docs_path.is_dir():
        logger.error(f"Directory '{docs_dir}' not found.")
        return

    pdf_files = list(docs_path.glob("*.pdf"))
    if not pdf_files:
        logger.warning(f"No PDF files found in '{docs_dir}'.")
        return

    logger.info(f"Found {len(pdf_files)} PDF(s) in '{docs_dir}'. Starting ingestion...")

    documents = []
    total_pages_processed = 0
    pages_skipped = 0

    for pdf_file in pdf_files:
        logger.info(f"Processing: {pdf_file.name}")
        try:
            reader = PdfReader(str(pdf_file))
            for page_no, page in enumerate(reader.pages):
                total_pages_processed += 1
                text = page.extract_text()

                if not text:
                    pages_skipped += 1
                    continue

                text_lower = text.lower()

                # Conservative TOC filter
                if "table of contents" in text_lower:
                    logger.info(f"  Skipping TOC: {pdf_file.name} page {page_no+1}")
                    pages_skipped += 1
                    continue

                if text.count("....") > 5:
                    logger.info(f"  Skipping TOC-like page: {pdf_file.name} page {page_no+1}")
                    pages_skipped += 1
                    continue

                doc = Document(
                    page_content=text,
                    metadata={
                        "source": pdf_file.name,
                        "page_no": page_no + 1
                    }
                )
                documents.append(doc)
                
        except Exception as e:
            logger.error(f"Failed to process {pdf_file.name}: {e}")

    logger.info("Splitting documents into chunks...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150
    )
    chunks = splitter.split_documents(documents)

    logger.info("Generating embeddings and building FAISS index...")
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    vectorstore = FAISS.from_documents(chunks, embeddings)

    logger.info(f"Saving vector store to '{index_dir}'...")
    Path(index_dir).mkdir(exist_ok=True)
    vectorstore.save_local(index_dir)

    elapsed_time = time.time() - start_time
    logger.info(
        f"Indexing complete in {elapsed_time:.2f} seconds.\n"
        f"  Total PDFs processed: {len(pdf_files)}\n"
        f"  Total pages scanned: {total_pages_processed}\n"
        f"  Pages skipped: {pages_skipped}\n"
        f"  Total chunks created: {len(chunks)}"
    )

if __name__ == "__main__":
    build_index()
