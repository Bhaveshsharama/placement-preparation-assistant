# Placement Preparation Assistant: Resume & Interview Guide

## 1. Resume Bullets
*Choose 3-4 that best fit your profile.*

- **Built a local RAG pipeline** to query placement notes (OS, DBMS, CN, DSA) and dynamically uploaded PDFs using Langchain, FAISS, and PyPDF, mapping answers to exact source documents and pages.
- **Integrated open-source embeddings** (`all-MiniLM-L6-v2`) and **Llama 3.1** via the Groq API to generate low-latency, strictly grounded explanations and targeted interview topic questions.
- **Implemented safe content ingestion** by designing custom Table of Contents filtering and structured chunking techniques, minimizing irrelevant context fed to the LLM.
- **Developed a polished, interactive web interface** using Streamlit that securely handles API calls, constructs isolated FAISS indices using `io.BytesIO` streams, and manages robust `session_state` caching.

---

## 2. The 30-Second Explanation (Elevator Pitch)
"For my placement preparation, I built a Retrieval-Augmented Generation system over my core CS subject notes. It uses a Python script to ingest and chunk my PDFs into a FAISS vector database using HuggingFace embeddings. When I ask a question via the Streamlit UI, the system retrieves the most relevant chunks, passes them as strict context to Llama-3.1 via the Groq API, and gives me a summarized answer along with the exact source file and page numbers it used. I've also implemented an Interview Mode that can digest any subject and organically generate questions, and a dynamic upload flow where I can drop in unindexed PDFs and it seamlessly builds temporary in-memory vectors directly into the search space!"

---

## 3. The 2-Minute Explanation (Deep Dive)
"I wanted a highly accurate way to query my OS, DBMS, Networks, and DSA notes without hallucination, so I built a RAG-based assistant. 

The architecture is split into modular systems. The first is an offline ingestion script, `build_index.py`. It uses PyPDF to read the documents, strips out Table of Contents pages using a custom text filter, and chunks the text using Langchain’s RecursiveCharacterTextSplitter. I chose `all-MiniLM-L6-v2` for embeddings because it runs fast and efficiently on CPU, then saved the vectors to a local FAISS index.

The second part is the retrieval and generation core, `ask.py`. When a query comes in, it loads the FAISS index and performs a similarity search to fetch the top chunks. It extracts the metadata from these chunks to build a citation map showing exactly which file and page numbers were hit. A key constraint I put in the prompt is strict grounding: if the answer isn't in the context, the LLM must refuse to answer rather than hallucinate outside knowledge. On top of standard queries, I also built a dynamic targeted Interview Mode abstraction that bounds retrieval purely underneath subset FAISS logic to craft highly cohesive interview questionnaires.

Finally, the frontend is built in Streamlit (`app.py`), providing a clean search bar displaying Markdown alongside extracted citations. I additionally integrated an Upload tool (`upload_docs.py`), which perfectly intercepts binary file streams natively from Streamlit to construct completely isolated in-memory FAISS indices inside `session_state`. This means temporary PDFs can be processed instantly without polluting static directories. It’s highly performant, remarkably flexible, and rigorously verified."

---

## 4. Likely Follow-Up Questions & Answers

**Q1: Why did you use FAISS instead of a managed vector database like Pinecone or Chroma?**
*Answer:* I wanted to keep the architecture simple, entirely local, and free of unnecessary moving parts for v1. FAISS is incredibly fast and lightweight for a static set of notes. Since the notes don't change very often, an offline local build was the most efficient engineering choice compared to managing a DB server or remote connection.

**Q2: How do you handle hallucinations?**
*Answer:* Two main ways. First, I use a `k=3` similarity search and keep chunk sizes small (800 chars) so the context window remains focused and highly relevant. Second, the system prompt explicitly instructs the LLM that it is a Placement Preparation Assistant, that it must use *only* the provided context, and instructs it to output a specific fallback string ("I could not find the answer...") if the information isn't present.

**Q3: Why Groq and Llama 3.1 instead of OpenAI?**
*Answer:* I wanted to leverage open-weights models like Llama 3.1, and Groq provides LPU-accelerated inference which gives noticeably lower latency for generation compared to standard API providers. This made the Chatbot UI feel much more responsive.

**Q4: How did you handle bad data or structural pages like Tables of Contents?**
*Answer:* During the ingestion phase, after extracting text, I convert it to lowercase and check for common TOC patterns (like "table of contents" and sequences of dots "...."). If matched, the ingestion loop skips embedding that page to keep the vector space clean from index pollution.
