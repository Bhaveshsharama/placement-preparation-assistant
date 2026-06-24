import os
from ask import (
    ask_question,
    generate_interview_questions,
    generate_custom_interview_questions,
    embeddings
)
from upload_docs import process_uploaded_pdfs

REFUSAL = "I could not find the answer in the provided document."

# ---------------------------------------------------------
# Test Harness Helpers
# ---------------------------------------------------------
class MockUploadedFile:
    """A minimal adapter to simulate Streamlit's UploadedFile for testing backend processing."""
    def __init__(self, filepath):
        self.name = os.path.basename(filepath)
        with open(filepath, "rb") as f:
            self._content = f.read()

    def getvalue(self):
        return self._content

# Testing metrics state
RESULTS = {"passed": 0, "failed": 0}

def check(condition, message):
    if condition:
        print(f"  [PASS] {message}")
        RESULTS["passed"] += 1
    else:
        print(f"  [FAIL] {message}")
        RESULTS["failed"] += 1

def print_header(title):
    print(f"\n{'-'*60}")
    print(f"▶ {title}")
    print(f"{'-'*60}")

def validate_citations(citations):
    """Validates citations follow the exact dict[str, list[int]] schema."""
    check(isinstance(citations, dict), "Citations object is a valid dictionary")
    if citations:
        for src, pages in citations.items():
            check(isinstance(src, str) and ".pdf" in src.lower(), f"Valid document format: '{src}'")
            check(isinstance(pages, list) and len(pages) > 0, "Valid non-empty page list provided")
            check(all(isinstance(p, int) for p in pages), "All page references are integers")

# ---------------------------------------------------------
# Test Cases
# ---------------------------------------------------------
def test_baseline_qna():
    print_header("Test 1: Built-in Library -> Ask Question")
    queries = [
        "What is a process?",
        "Explain deadlock",
        "What are ACID properties?"
    ]

    for q in queries:
        print(f"\n  Query: '{q}'")
        try:
            answer, citations = ask_question(q)
            
            # Allow either a substantive answer or the exact refusal behavior
            valid_answer = (isinstance(answer, str) and len(answer) > 20) or (answer.strip() == REFUSAL)
            check(valid_answer, "Answer efficiently generated or correctly refused")
            
            if answer.strip() != REFUSAL:
                validate_citations(citations)
            else:
                print("  [INFO] Refusal encountered, bypassing citation validation.")
                
        except Exception as e:
            check(False, f"Exception occurred evaluating {q}: {e}")

def test_baseline_interview():
    print_header("Test 2: Built-in Library -> Interview Mode")
    subjects = ["Operating Systems", "DBMS"]

    for subj in subjects:
        print(f"\n  Subject: '{subj}'")
        try:
            questions, citations = generate_interview_questions(subj, 5)
            check(isinstance(questions, str) and len(questions) > 50, "Questions generated and reasonably formatted")
            validate_citations(citations)
        except Exception as e:
            check(False, f"Exception during interview generation for {subj}: {e}")

def test_uploaded_qna(test_pdf_path):
    print_header("Test 3: Uploaded PDFs -> Ask Question")
    
    if not os.path.exists(test_pdf_path):
        print(f"  [SKIP] Test PDF not found at: {test_pdf_path}")
        return None

    try:
        mock_file = MockUploadedFile(test_pdf_path)
        print("  Processing temporary vectorstore...")
        custom_vs = process_uploaded_pdfs([mock_file], embeddings)
        check(custom_vs is not None, "Temporary FAISS VectorStore created successfully")

        q = "What is the main topic of this document?"
        print(f"\n  Query: '{q}'")
        answer, citations = ask_question(q, custom_vectorstore=custom_vs)
        
        valid_answer = (isinstance(answer, str) and len(answer) > 10) or (answer.strip() == REFUSAL)
        check(valid_answer, "Valid answer string mapped from temporary VS or refused safely")
        
        if answer.strip() != REFUSAL:
            validate_citations(citations)

        return custom_vs

    except Exception as e:
        check(False, f"Exception during uploaded Q&A: {e}")
        return None

def test_uploaded_interview(custom_vs):
    print_header("Test 4: Uploaded PDFs -> Interview Mode")
    
    if not custom_vs:
        print("  [SKIP] Skipping due to missing custom vectorstore.")
        return

    try:
        print("  Generating 5 questions dynamically...")
        questions, citations = generate_custom_interview_questions(custom_vs, 5)
        check(isinstance(questions, str) and len(questions) > 50, "Questions string successfully generated")
        validate_citations(citations)
    except Exception as e:
        check(False, f"Exception during dynamic interview generation: {e}")

def test_guard_rails():
    print_header("Test 5: Explicit Guard-Rail Checks")
    
    print("\n  Check: Empty / Unrelated Global Query")
    try:
        ans, cites = ask_question("How to bake a chocolate cake?")
        check(REFUSAL in ans, "Strict REFUSAL constant engaged perfectly.")
    except Exception as e:
        check(False, f"Exception: {e}")
        
    print("\n  Check: Empty Uploaded Document Parsing")
    try:
        class EmptyFile:
            name="empty.pdf"
            def getvalue(self): return b""
            
        empty_vs = process_uploaded_pdfs([EmptyFile()], embeddings)
        check(empty_vs is None, "Empty/Corrupted PDF stream correctly returns None rather than crash")
    except Exception as e:
        check(False, f"Exception handling empty PDF: {e}")
        
    print("\n  Check: Interview Generating with Missing Vectorstore")
    try:
        ans, cites = generate_custom_interview_questions(None, 5)
        check(isinstance(ans, str) and ("System Error" in ans or "Not enough" in ans), "Returns safe error string rather than crashing on None VS")
        check(isinstance(cites, dict) and len(cites) == 0, "Returns correctly empty citation dict on VS None failure")
    except Exception as e:
        check(False, f"Exception crashing on missing VS: {e}")

# ---------------------------------------------------------
# Execution
# ---------------------------------------------------------
if __name__ == "__main__":
    print("===========================================================")
    print(" PLACEMENT PREPARATION ASSISTANT - INTEGRATION SMOKE TESTS")
    print("===========================================================")
    
    if not os.getenv("GROQ_API_KEY"):
        print("\n[!] WARNING: GROQ_API_KEY not mapped. Large sections will fail.")

    test_baseline_qna()
    test_baseline_interview()
    
    # Prefer a dedicated testing asset path
    test_asset_path = "tests/sample_pdfs/sample_os_notes.pdf"
    if not os.path.exists(test_asset_path):
        # Graceful fallback to guarantee testing runs
        test_asset_path = "documents/OS.pdf"
        print(f"\n[i] Falling back to '{test_asset_path}' for upload tests (sample missing).")
        
    upload_vs = test_uploaded_qna(test_asset_path)
    test_uploaded_interview(upload_vs)
    
    test_guard_rails()

    print(f"\n{'='*60}")
    print(f" TEST RUN COMPLETE | PASS: {RESULTS['passed']} - FAIL: {RESULTS['failed']}")
    print(f"{'='*60}")
