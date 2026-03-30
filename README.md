# Aviation Document RAG Chatbot

A Retrieval-Augmented Generation (RAG) chatbot that answers questions strictly from provided aviation PDFs. Built with FastAPI, FAISS, and modern NLP tools, it supports robust ingestion, retrieval, evaluation, and reporting.

---

## Features
- **Document Ingestion:** Upload and index aviation PDFs for semantic search.
- **Strict Grounded QA:** Answers are always grounded in the ingested documents, with citations.
- **API Endpoints:**
  - `POST /ingest` — Ingest new PDFs
  - `POST /query` (or `/ask`) — Ask questions, get answers, citations, and debug info
  - `GET /health` — Health check
- **Evaluation Pipeline:** Automated script to benchmark answer quality, grounding, and hallucination rate.
- **Markdown Reporting:** Generates a detailed evaluation report with metrics and qualitative analysis.

---

## Quickstart

### 1. Install Requirements
```
pip install -r requirements.txt
```

### 2. Start the API Server
```
uvicorn main:app
```

### 3. Ingest Documents
Upload PDFs via the `/ingest` endpoint (see API usage below).

### 4. Ask Questions
Use `/query` (or `/ask`) to get grounded answers with citations.

### 5. Evaluate and Report
```
python evaluate.py
python generate_report.py
```
View `report.md` for results.

---

## API Usage

### Ingest Documents
```
curl -X POST "http://127.0.0.1:8000/ingest" -F "files=@yourfile.pdf"
```

### Ask a Question
```
curl -X POST "http://127.0.0.1:8000/query" -H "Content-Type: application/json" -d '{"query": "What is the speed of radio waves?"}'
```

### Ask with Debug Info
```
curl -X POST "http://127.0.0.1:8000/query" -H "Content-Type: application/json" -d '{"query": "What is the speed of radio waves?", "debug": true}'
```

### Health Check
```
curl http://127.0.0.1:8000/health
```

---

## Evaluation & Reporting
- `evaluate.py`: Runs a set of questions through the API and saves results.
- `generate_report.py`: Creates `report.md` with retrieval hit-rate, faithfulness, hallucination rate, and qualitative analysis.

---

## Project Structure
- `main.py` — FastAPI app with all endpoints
- `config.py` — Configuration
- `evaluate.py` — Evaluation script
- `generate_report.py` — Markdown report generator
- `store/` — FAISS vectorstore
- `uploads/` — Uploaded PDFs
- `report.md` — Evaluation report

---

## Credits
Built by [Your Name]. Powered by FastAPI, FAISS, LangChain, and HuggingFace.

---

## License
[MIT License]
