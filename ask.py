import os
from collections import defaultdict
from typing import Tuple, Dict, List

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

# Initialize resources once at module level for efficiency in Streamlit
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

index_dir = "faiss_index"
if os.path.exists(index_dir):
    vectorstore = FAISS.load_local(
        index_dir,
        embeddings,
        allow_dangerous_deserialization=True
    )
else:
    vectorstore = None

# Precompute chunks by source mapping for Interview Mode robustness
chunks_by_source = defaultdict(list)
if vectorstore:
    # vectorstore.docstore._dict contains all chunks with UUID keys
    for doc in vectorstore.docstore._dict.values():
        source = doc.metadata.get("source")
        if source:
            chunks_by_source[source].append(doc)

api_key = os.getenv("GROQ_API_KEY")
client = Groq(api_key=api_key) if api_key else None

def ask_question(query: str, custom_vectorstore=None) -> Tuple[str, Dict[str, List[int]]]:
    """Retrieve context and answer the query using the Placement Assistant knowledge base."""
    vs = custom_vectorstore if custom_vectorstore else vectorstore
    
    if not vs:
        return "System Error: FAISS index not found. Please run build_index.py first.", {}
    if not client:
        return "System Error: Groq API key is missing. Please check your .env file.", {}

    results = vs.similarity_search_with_score(query, k=3)
    
    if not results:
        return "I could not find the answer in the provided document.", {}

    evidence_set = []
    citation_map = defaultdict(set)

    for doc, score in results:
        citation_map[doc.metadata["source"]].add(doc.metadata["page_no"])
        evidence_set.append({
            "doc": doc,
            "score": score
        })

    # Convert sets to sorted lists for clean JSON/UI rendering
    sorted_citations = {
        source: sorted(list(pages))
        for source, pages in citation_map.items()
    }

    context = "\n\n".join(
        item["doc"].page_content
        for item in evidence_set
    )

    prompt = f"""
    You are a Placement Preparation Assistant helping computer science students.
    Use ONLY the provided context to answer the question.
    Do not use outside knowledge. Do not hallucinate.

    If the answer is not present in the context or the context is unrelated, output exactly:
    "I could not find the answer in the provided document."

    Context:
    {context}

    Question:
    {query}
    """

    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    return response.choices[0].message.content, sorted_citations

# Subject to PDF filename mapping for Interview Mode
SUBJECT_MAP = {
    "DBMS": "DBMS.pdf",
    "Operating Systems": "OS.pdf",
    "Computer Networks": "CN.pdf",
    "DSA": "DSA.pdf",
    "Behavioral": "behavioral.pdf",
}

def generate_interview_questions(subject: str, num_questions: int) -> Tuple[str, Dict[str, List[int]]]:
    """Generate grounded interview questions from subject-specific chunks."""
    if not vectorstore:
        return "System Error: FAISS index not found. Please run build_index.py first.", {}
    if not client:
        return "System Error: Groq API key is missing. Please check your .env file.", {}

    target_file = SUBJECT_MAP.get(subject)
    if not target_file:
        return f"System Error: Unknown subject '{subject}'.", {}

    # Gather subject-specific subset
    subject_docs = chunks_by_source.get(target_file, [])
    
    # Guard against insufficient content
    if len(subject_docs) < 5:
        return f"Not enough indexed content found for {subject} to generate grounded interview questions.", {}

    # Create a temporary FAISS retriever/vectorstore for this subset
    temp_vectorstore = FAISS.from_documents(subject_docs, embeddings)

    # Perform retrieval only over the subject-specific subset
    broad_query = f"{subject} important placement interview concepts"
    results = temp_vectorstore.similarity_search_with_score(broad_query, k=8)

    citation_map = defaultdict(set)
    for doc, score in results:
        citation_map[doc.metadata["source"]].add(doc.metadata["page_no"])

    sorted_citations = {
        source: sorted(list(pages))
        for source, pages in citation_map.items()
    }

    context = "\n\n".join(doc.page_content for doc, score in results)

    prompt = f"""
    You are an expert Placement Preparation Assistant helping computer science students prepare for technical and behavioral interviews.
    Using ONLY the provided context, generate exactly {num_questions} high-quality, placement-relevant interview questions on {subject}.
    Prefer important conceptual questions over obscure trivia.
    Do not use outside knowledge. Do not hallucinate.

    For each question, include a brief 1-2 line answer hint.

    Format:
    1. **Question:** <question>
       **Hint:** <brief answer hint>

    Context:
    {context}
    """

    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    return response.choices[0].message.content, sorted_citations

def generate_custom_interview_questions(custom_vectorstore, num_questions: int) -> Tuple[str, Dict[str, List[int]]]:
    """Generate grounded interview questions from a temporary uploaded vectorstore."""
    if not custom_vectorstore:
        return "System Error: Custom FAISS index not found.", {}
    if not client:
        return "System Error: Groq API key is missing. Please check your .env file.", {}

    # Query broadly across the uploaded document(s)
    broad_query = "important placement interview concepts key topics fundamentals"
    
    # Cap retrieval size based on available chunks to prevent FAISS errors
    k_chunks = min(8, custom_vectorstore.index.ntotal) if hasattr(custom_vectorstore, 'index') else 8
    results = custom_vectorstore.similarity_search_with_score(broad_query, k=k_chunks)

    if not results:
        return "Not enough relevant content found in the uploaded PDFs to generate interview questions.", {}

    citation_map = defaultdict(set)
    for doc, score in results:
        citation_map[doc.metadata["source"]].add(doc.metadata["page_no"])

    sorted_citations = {
        source: sorted(list(pages))
        for source, pages in citation_map.items()
    }

    context = "\n\n".join(doc.page_content for doc, score in results)

    prompt = f"""
    You are an expert Placement Preparation Assistant helping computer science students prepare for technical and behavioral interviews.
    Using ONLY the provided context from the user's uploaded documents, generate exactly {num_questions} high-quality, placement-relevant interview questions based on the overall content.
    Prefer important conceptual questions over obscure trivia.
    Do not use outside knowledge. Do not hallucinate.

    For each question, include a brief 1-2 line answer hint.

    Format:
    1. **Question:** <question>
       **Hint:** <brief answer hint>

    Context:
    {context}
    """

    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    return response.choices[0].message.content, sorted_citations

if __name__ == "__main__":
    if vectorstore and client:
        answer, citations = ask_question("What is process?")
        print(answer)
        print(citations)
    else:
        print("Initialization failed. Check index and API key.")