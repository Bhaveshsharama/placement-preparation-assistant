import io
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

def process_uploaded_pdfs(uploaded_files, embeddings):
    """Processes uploaded Streamlit PDF files into a temporary FAISS vectorstore."""
    documents = []
    
    for file in uploaded_files:
        pdf_stream = io.BytesIO(file.getvalue())
        reader = PdfReader(pdf_stream)
        
        for i, page in enumerate(reader.pages):
            text = page.extract_text()
            if text and text.strip():
                documents.append(Document(
                    page_content=text,
                    metadata={
                        "source": file.name,
                        "page_no": i + 1
                    }
                ))
                
    if not documents:
        return None
        
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150,
        length_function=len
    )
    
    chunks = text_splitter.split_documents(documents)
    
    if not chunks:
        return None
    
    # Create and return the temporary vectorstore
    vectorstore = FAISS.from_documents(chunks, embeddings)
    return vectorstore
