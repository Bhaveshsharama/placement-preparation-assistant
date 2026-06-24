# Placement Preparation Assistant

A Retrieval-Augmented Generation (RAG) system built to query placement preparation notes (Operating Systems, DBMS, Computer Networks, DSA, and Behavioral) and dynamically uploaded PDFs with precise citations and grounded answers.

## Features
- **Dual Knowledge Sources:** Out-of-the-box support for both a persistent pre-indexed interview prep library and dynamic on-the-fly FAISS vectorstores for custom uploaded PDFs.
- **Interview Mode:** Generates targeted technical interview questions natively aligned to specific subjects or uploaded texts without relying on strict prompts.
- **Offline Indexing:** Processes PDFs, chunks content, and builds a local FAISS vector index using HuggingFace embeddings.
- **Robust Answer Generation:** Uses Llama 3.1 (via Groq API) to generate answers grounded *strictly* in the provided context. If the answer isn't in the notes, the system gracefully refuses to hallucinate.
- **Accurate Citations:** Every answer maps directly to the source document and page number for easy reference.
- **Clean Streamlit UI:** A simple, polished, and responsive web interface utilizing `st.session_state` for robust caching.

## Tech Stack
- **UI:** Streamlit
- **LLM Engine:** Llama-3.1-8b-instant (via Groq API)
- **Embeddings:** `sentence-transformers/all-MiniLM-L6-v2` (HuggingFace via Langchain)
- **Vector Store:** FAISS
- **Document Processing:** PyPDF & Langchain RecursiveCharacterTextSplitter

## Architecture Overview
The system is cleanly divided into modular endpoints:
1. `build_index.py` – Ingests core library PDFs from the `documents/` folder, safely filters out Table of Contents pages, chunks the text, computes MiniLM embeddings, and saves a local FAISS index.
2. `upload_docs.py` - Dynamically parses Streamlit `UploadedFile` objects strictly in memory using `io.BytesIO`. Splits the texts and spins up isolated temporary FAISS indices to prevent persistent data pollution.
3. `ask.py` – Loads FAISS indices and handles incoming queries across both the global knowledge baseline and custom user vectorstores. 
4. `app.py` – The interactive frontend. It robustly captures user states, seamlessly swaps underlying context layers, and maps Markdown/Citations to UI blocks.

## Project Setup

### 1. Requirements
Ensure you have Python 3.9+ installed. Install the dependencies:
```bash
pip install -r requirements.txt
```

### 2. Environment Variables
Create a `.env` file in the root directory and add your Groq API key:
```ini
GROQ_API_KEY=your_actual_api_key_here
```

### 3. Adding Documents
Place any relevant PDF notes into the `documents/` folder. The base system uses:
- `OS.pdf`
- `DBMS.pdf`
- `CN.pdf`
- `DSA.pdf`
- `behavioral.pdf`

### 4. Build the Index
Run the indexing script offline before starting the app. This processes the persistent PDFs and generates the FAISS index:
```bash
python build_index.py
```

### 5. Run the Application
```bash
streamlit run app.py
```
The app will open automatically in your browser at `http://localhost:8501`.

## Example Usage
- "What is a process?"
- "Compare TCP and UDP."
- Select *Upload PDFs* and drag a document.
- Swap to *Interview Mode*, select "10 Questions" and generate a custom evaluation block off the text.

## Limitations
- Only processes text inside PDFs (skips complex diagrams or images).
- Context window and token limits are tied to the Groq API limits.
- Operates primarily on an exact semantic match using dense embeddings, without BM25/keyword reranking.

## Future Improvements
- Implement hybrid search (Dense + BM25) for better term-matching accuracy.
- Add a cross-encoder ranking step to prioritize retrieved chunks.
- Support multi-modal inputs.
- Add session memory to support follow-up questions contextually.
