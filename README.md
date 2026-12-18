# DocuMind – AI Document Assistant (RAG)

DocuMind lets a user upload PDF documents, ask natural-language questions, retrieve semantically relevant passages, and generate answers grounded in those passages.

## Features
- Multiple PDF upload and text extraction
- Text chunking with overlap
- Local Hugging Face sentence-transformer embeddings
- FAISS vector similarity search
- Groq LLM answer generation
- Source file and page references
- Basic retrieval evaluation script
- Optional Langfuse tracing using `@observe`

## Architecture
PDF → PyPDF text extraction → chunking → Sentence Transformers embeddings → FAISS → top-k retrieval → Groq LLM → answer + sources.

## Requirements
- Python 3.10 or 3.11 recommended
- Internet connection for initial model download and Groq API
- Free Groq API key: https://console.groq.com/

## Run locally

### 1. Download or clone this repository
```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd documind-ai
```

### 2. Create a virtual environment
Windows:
```powershell
py -3.11 -m venv .venv
.venv\Scripts\activate
```
macOS/Linux:
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install packages
```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Start the app
```bash
streamlit run app.py
```
Open the local URL shown in the terminal (usually http://localhost:8501).

### 5. Use the application
1. Paste your Groq API key into the sidebar.
2. Upload one or more text-based PDFs.
3. Click **Process documents**.
4. Ask a question in the chat box.
5. Expand **Sources used** to inspect retrieved passages and pages.

## Langfuse setup (optional but recommended)
1. Create a project at https://cloud.langfuse.com/.
2. Copy the project's public and secret keys.
3. Set environment variables before launching Streamlit.

Windows PowerShell:
```powershell
$env:LANGFUSE_PUBLIC_KEY="your_public_key"
$env:LANGFUSE_SECRET_KEY="your_secret_key"
$env:LANGFUSE_HOST="https://cloud.langfuse.com"
streamlit run app.py
```

macOS/Linux:
```bash
export LANGFUSE_PUBLIC_KEY="your_public_key"
export LANGFUSE_SECRET_KEY="your_secret_key"
export LANGFUSE_HOST="https://cloud.langfuse.com"
streamlit run app.py
```
The `@observe()` decorators instrument retrieval and answer-generation functions when a compatible Langfuse SDK is configured. Confirm traces appear in your Langfuse project before recording the demo. If the SDK version or account setup differs, consult the current Langfuse Python SDK documentation.

## Evaluation
This repository includes `evaluate.py`, a simple retrieval hit-rate evaluator.
1. Create an `evaluation_docs` folder.
2. Add sample PDFs.
3. Edit `TEST_CASES` in `evaluate.py` with questions and exact expected keywords present in the PDFs.
4. Run:
```bash
python evaluate.py
```
Report the number of test questions whose expected keyword appeared in the top-4 retrieved chunks. This is a retrieval metric, not a complete measure of answer correctness. For a stronger evaluation, manually score answer correctness, faithfulness to retrieved context, and citation accuracy on a fixed test set.

## Limitations
- Scanned/image-only PDFs need OCR; this version extracts selectable PDF text.
- The vector index is held in memory and is rebuilt when the app session restarts.
- Groq API usage is subject to the provider's free-tier limits and model availability.
- Do not upload confidential documents or expose API keys in GitHub.

## Suggested demo flow (5–10 minutes)
1. Explain the problem and objective (45 seconds).
2. Show GitHub repository and architecture (60 seconds).
3. Upload a sample PDF and process it (60 seconds).
4. Ask 2–3 questions, including one answer not in the document (2 minutes).
5. Show retrieved sources and page numbers (45 seconds).
6. Show evaluation script and results (60 seconds).
7. Open Langfuse and show traces (60 seconds, only after verifying traces exist).
8. Explain limitations and future improvements (30 seconds).

## Future scope
- OCR for scanned PDFs
- Persistent vector database
- User authentication and document-level access control
- More robust automated evaluation
- Streaming responses and conversation memory
