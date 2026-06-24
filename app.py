import streamlit as st
from ask import ask_question, generate_interview_questions, generate_custom_interview_questions, SUBJECT_MAP, embeddings
from upload_docs import process_uploaded_pdfs

REFUSAL = "I could not find the answer in the provided document."

# Page Configuration
st.set_page_config(
    page_title="Placement Preparation Assistant",
    layout="centered"
)

# Custom CSS for Sleek UI
st.markdown("""
<style>
    .stTextInput input {
        border-radius: 4px;
        padding: 10px;
    }
    div[data-testid="stSidebarNav"] {
        display: none;
    }
</style>
""", unsafe_allow_html=True)

# Header
st.title("Placement Preparation Assistant")
st.caption("Search across core CS concepts and custom uploads with guaranteed citations.")
st.divider()

# Knowledge Source Selector
source_type = st.radio(
    "Knowledge Source",
    ["Interview Prep Library", "Upload PDFs"],
    horizontal=True
)

st.divider()

if source_type == "Interview Prep Library":
    mode = st.radio(
        "Select mode",
        ["Ask Question", "Interview Mode"],
        horizontal=True
    )

    # ── Ask Question Mode ──
    if mode == "Ask Question":
        query = st.text_input(
            "Ask a question",
            placeholder="Example: What is Deadlock?"
        )

        if st.button("Search", type="primary"):
            if not query.strip():
                st.warning("Please enter a question to proceed.")
                st.stop()

            with st.spinner("Searching notes..."):
                try:
                    answer, citations = ask_question(query)
                    if answer.startswith("System Error:"):
                        st.error(answer)
                        st.stop()

                    st.divider()
                    st.subheader("Answer")
                    with st.container(border=True):
                        st.markdown(answer)

                    if citations and answer.strip() != REFUSAL:
                        st.subheader("Sources")
                        for source, pages in citations.items():
                            pages_string = ", ".join(map(str, sorted(pages)))
                            with st.container(border=True):
                                st.markdown(f"**{source}**")
                                st.caption(f"Pages: {pages_string}")
                except Exception as e:
                    st.error(f"An error occurred while generating the answer: {e}")

    # ── Interview Mode ──
    else:
        st.subheader("Interview Question Generator")
        st.caption("Generate strictly grounded interview questions from your notes.")

        col1, col2 = st.columns(2)
        with col1:
            subject = st.selectbox("Topic", list(SUBJECT_MAP.keys()))
        with col2:
            num_questions = st.selectbox("Number of questions", [5, 10])

        if st.button("Generate Questions", type="primary"):
            with st.spinner(f"Generating {num_questions} questions for {subject}..."):
                try:
                    questions, citations = generate_interview_questions(subject, num_questions)
                    if questions.startswith("System Error:"):
                        st.error(questions)
                        st.stop()

                    st.divider()
                    st.subheader("Questions")
                    with st.container(border=True):
                        st.markdown(questions)

                    if citations:
                        st.subheader("Sources")
                        for source, pages in citations.items():
                            pages_string = ", ".join(map(str, sorted(pages)))
                            with st.container(border=True):
                                st.markdown(f"**{source}**")
                                st.caption(f"Pages: {pages_string}")
                except Exception as e:
                    st.error(f"An error occurred while generating questions: {e}")

elif source_type == "Upload PDFs":
    st.subheader("Custom Document Parsing")
    uploaded_files = st.file_uploader(
        "Upload reference material", 
        type="pdf", 
        accept_multiple_files=True
    )
    
    if uploaded_files:
        current_files_signature = [(f.name, f.size) for f in uploaded_files]
        if "uploaded_signature" not in st.session_state or st.session_state["uploaded_signature"] != current_files_signature:
            with st.spinner("Processing uploaded documents..."):
                try:
                    vs = process_uploaded_pdfs(uploaded_files, embeddings)
                    st.session_state["uploaded_vs"] = vs
                    st.session_state["uploaded_signature"] = current_files_signature
                except Exception as e:
                    st.error(f"Error processing PDFs: {e}")
                    st.stop()
                    
        custom_vs = st.session_state.get("uploaded_vs")
        
        if not custom_vs:
            st.error("No extractable text found in uploaded documents. Please try a different PDF.")
        else:
            mode_upload = st.radio(
                "Select action",
                ["Ask Question", "Interview Mode"],
                horizontal=True,
                key="upload_mode"
            )

            if mode_upload == "Ask Question":
                query = st.text_input(
                    "Ask a question based on your uploads",
                    placeholder="Enter your specific query here."
                )
                
                if st.button("Search Uploads", type="primary"):
                    if not query.strip():
                        st.warning("Please enter a question.")
                        st.stop()
                        
                    with st.spinner("Searching uploaded docs..."):
                        try:
                            answer, citations = ask_question(query, custom_vectorstore=custom_vs)
                            if answer.startswith("System Error:"):
                                st.error(answer)
                                st.stop()
                                
                            st.divider()
                            st.subheader("Answer")
                            with st.container(border=True):
                                st.markdown(answer)
                                
                            if citations and answer.strip() != REFUSAL:
                                st.subheader("Sources")
                                for source, pages in citations.items():
                                    pages_string = ", ".join(map(str, sorted(pages)))
                                    with st.container(border=True):
                                        st.markdown(f"**{source}**")
                                        st.caption(f"Pages: {pages_string}")
                        except Exception as e:
                            st.error(f"An error occurred while generating the answer: {e}")
                            
            else:
                st.caption("Generate interview questions exclusively from your uploaded documents.")
                num_questions_upload = st.selectbox("Number of questions", [5, 10], key="num_q_upload")
                
                if st.button("Generate Upload Questions", type="primary"):
                    with st.spinner(f"Generating {num_questions_upload} questions..."):
                        try:
                            questions, citations = generate_custom_interview_questions(custom_vs, num_questions_upload)
                            if questions.startswith("System Error:"):
                                st.error(questions)
                                st.stop()
                                
                            st.divider()
                            st.subheader("Questions")
                            with st.container(border=True):
                                st.markdown(questions)
                                
                            if citations:
                                st.subheader("Sources")
                                for source, pages in citations.items():
                                    pages_string = ", ".join(map(str, sorted(pages)))
                                    with st.container(border=True):
                                        st.markdown(f"**{source}**")
                                        st.caption(f"Pages: {pages_string}")
                        except Exception as e:
                            st.error(f"An error occurred while generating questions: {e}")
    else:
        st.session_state.pop("uploaded_vs", None)
        st.session_state.pop("uploaded_signature", None)
        st.info("Upload one or more PDF files to continue using the custom modes.")

# Sidebar
with st.sidebar:
    st.title("Assistant Menu")
    st.divider()
    
    st.subheader("About")
    st.write(
        "A strict, hallucination-free retrieval system designed specifically for CS placement interviews. "
        "Built securely using local FAISS chunking and isolated context constraints."
    )
    
    st.divider()
    
    st.subheader("Supported Modes")
    st.markdown(
        """
        **Ask Question**: Direct semantic Q&A with required text-evidence constraints.\n
        **Interview Mode**: Dynamically generates conceptual interview matrices bounding to specific source logic.
        """
    )
    
    st.divider()
    
    st.subheader("Sample Queries")
    st.markdown(
        """
        - "Define process vs thread"
        - "Compare TCP and UDP"
        - "How does deadlock work?"
        - "What is an index in DBMS?"
        """
    )
