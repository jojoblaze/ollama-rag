# RAG-agent

A small local Retrieval-Augmented Generation (RAG) agent built with Streamlit, LangChain components and a local Chroma-backed vector store. It lets you upload PDF documents, index them into a local vector DB, and chat with your documents using a local LLM (Ollama).

Files of interest
- `app.py` — Streamlit app (UI + chat logic).
- `tools.py` — Ingestion and vector DB helpers (`create_db`, `load_vector_db`).
- `local_chroma_db/` — Default location for the persisted vector DB (SQLite/persist directory).
- `temp_pdfs/` — Drop PDF files here if you want to ingest them via scripts (the Streamlit UI also supports uploads).

Quick overview
- The app uses a local LLM via the `Ollama` wrapper (from `langchain_community.llms`).
- Documents are loaded with `PyPDFLoader`, split with `RecursiveCharacterTextSplitter`, embedded with `HuggingFaceEmbeddings`, and stored in a Chroma-backed DB via `langchain_chroma`.

Prerequisites
- Python 3.10+ recommended.
- A running Ollama instance (or compatible LLM endpoint) if you want to use local LLM inference.
- Enough disk space for the vector DB and temporary PDFs.

Environment variables
- `VECTOR_DB_DIR` — Directory where the vector DB is persisted. (Example: `./local_chroma_db`)
- `EMBEDDING_MODEL_NAME` — Hugging Face / Sentence Transformers model name used for embeddings (example: `all-MiniLM-L6-v2` or `sentence-transformers/all-MiniLM-L6-v2`).
- `OLLAMA_MODEL` — Model name served by your Ollama instance (example: `llama-3`).
- `OLLAMA_BASE_URL` — Base URL for your Ollama server (example: `http://localhost:11434`).

Create a virtual environment
```bash
python -m venv .venv
source .venv/bin/activate
```

Install dependencies
```bash
pip install -r requirements.txt
```

Running the Streamlit app
```bash
# start the Streamlit UI
streamlit run app.py --server.port 8501
```
Open `http://localhost:8501` in your browser.

How to index documents
- Option A — Using the Streamlit UI:
  - Open the app, use the sidebar to upload PDFs (up to 5 at a time), then click "Process and Build Database".
- Option B — Programmatically (example):
  - Place PDFs into `temp_pdfs/` and run a small Python snippet:
```bash
python -c "from tools import create_db; import os; files=[os.path.join('temp_pdfs',f) for f in os.listdir('temp_pdfs') if f.endswith('.pdf')]; create_db(files)"
```

Rebuilding or clearing the DB
- By default the app persists the vector DB at `VECTOR_DB_DIR`.
- To rebuild from scratch, stop the app, remove the directory, and re-run ingestion:
```bash
rm -rf ./local_chroma_db
# then re-ingest via Streamlit UI or the command above
```

Troubleshooting
- Import errors: install the missing package shown in the traceback.
- Permissions errors removing DB: ensure read/write for the directory:
```bash
chmod -R u+rw ./local_chroma_db
```
- If the LLM connection fails: verify `OLLAMA_BASE_URL` and that your Ollama server is running.

Notes & recommendations
- The Streamlit UI handles uploads and triggers `create_db()` from `tools.py`.
- `EMBEDDING_MODEL_NAME` should point to a sentence-transformers model if you want fast, high-quality embeddings (e.g. `sentence-transformers/all-MiniLM-L6-v2`).
- For production or larger datasets, consider running embeddings and persistence as a background job.

Next steps you might want me to do
- Pin exact dependency versions by testing imports in a venv and update `requirements.txt`.
- Add a small CLI wrapper in `tools.py` (argparse/click) to make ingestion easier from the shell.
- Add an example `.env.example` showing recommended env values.

