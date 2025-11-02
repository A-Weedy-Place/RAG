# RAG Chatbot

Simple Retrieval-Augmented Generation (RAG) demo:
- FastAPI backend with a minimal web UI
- Document ingestion → FAISS vector store
- Sentence‑transformers embeddings
- Local Llama GGUF inference via llama-cpp-python

## Quick facts
- Main app: `app.py`
- Model helper: `download_models.py`
- Dockerfile + `docker-compose.yml` included
- Required files/folders are ignored in `.gitignore`: `models/`, `vectorstore/`, `data/raw/*.pdf`

## Prerequisites
- Python 3.10
- Git, Docker (optional)
- Enough disk space for model(s) (~1–2 GB depending on LLM)

## Local quick start
1. Create virtual env and install deps (Windows):
    ```powershell
    python -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt
    ```
2. Prepare directories and download LLM (automatic attempt):
    ```powershell
    python download_models.py
    ```
   If automatic download fails, follow the printed manual instructions.

3. Run the API:
    ```powershell
    uvicorn app:app --reload --host 0.0.0.0 --port 8000
    ```
4. Open the UI: http://localhost:8000

## Docker quick start
Build and run with Docker:
```bash
docker-compose up --build
```
Ports and volume mounts are configured in `docker-compose.yml` to persist models, data, and vectorstore.

## Usage (UI)
- Upload `.pdf` or `.txt` via Documents panel.
- Click "Process" to ingest documents (creates FAISS index).
- Ask questions in the Chat panel; source documents are shown with the response.
- Use "New Chat" to reset session memory.

## API (main endpoints)
- GET `/` — UI
- GET `/health` — health + model loaded flag
- POST `/upload` — upload a file (form multipart, field `file`)
- POST `/ingest` — ingest files from `data/raw` into FAISS
- POST `/chat` — chat; JSON body: `{ "session_id": "...", "message": "..." }`
- DELETE `/clear` — clear `data/raw`, `vectorstore`, and chat sessions

Response model for `/chat`:
- `session_id`, `bot_message`, `sources`, `timestamp`

## Key config (edit in `app.py`)
CONFIG = {
- `embedding_model`: HF sentence-transformers model
- `llm_path`: path to GGUF model (default `models/llm/...gguf`)
- `chunk_size`, `chunk_overlap`: text splitter
- `top_k`: number of retrieved docs
- `max_history`: max messages kept per session
}

## File structure (important)
- app.py — main FastAPI app + UI
- download_models.py — helper to create dirs and download LLM
- requirements.txt
- Dockerfile / docker-compose.yml
- data/raw — upload folder
- models/llm — GGUF LLM file
- models/embeddings — embeddings cache
- vectorstore — FAISS index

## Troubleshooting
- "No documents loaded" → run `/ingest` after uploading files or ensure `vectorstore/faiss_index` exists.
- LLM not found → place GGUF model at `models/llm/<model>.gguf` or re-run `download_models.py`.
- If package builds fail in Docker, install system build deps (Dockerfile already includes build-essential).

## Notes
- This is a demo: tune chunk sizes, embedding model, and LLM per your environment.
- Large model files and vectorstore are excluded from git by `.gitignore`.

If you want, I can add:
- example curl requests,
- a tiny health-check script, or
- a sample integration test hitting `/ingest` and `/chat`.