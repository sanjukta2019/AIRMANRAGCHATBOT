import json
import os
from pathlib import Path
from typing import List, Optional

from pydantic import BaseModel
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

from pypdf import PdfReader
from pdf2image import convert_from_path
import pytesseract

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_ollama import ChatOllama

from config import settings

load_dotenv()

print("MAIN.PY LOADED")
print("OLLAMA MODE ENABLED")

app = FastAPI(title="LangChain RAG API")

# Serve static chat.html
@app.get("/chat")
def chat_ui():
    return FileResponse("chat.html")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

_vectorstore: Optional[FAISS] = None
_documents: List[Document] = []


def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name=settings.EMBEDDING_MODEL_NAME,
        model_kwargs={"device": "cpu"}
    )


def load_vectorstore():
    global _vectorstore, _documents

    if settings.FAISS_INDEX_PATH.exists():
        _vectorstore = FAISS.load_local(
            str(settings.FAISS_INDEX_PATH),
            get_embeddings(),
            allow_dangerous_deserialization=True
        )
        _documents = list(_vectorstore.docstore._dict.values())
    else:
        _vectorstore = None
        _documents = []


def save_vectorstore():
    global _vectorstore
    if _vectorstore is not None:
        _vectorstore.save_local(str(settings.FAISS_INDEX_PATH))


def extract_pdf_text(file_path: Path) -> List[Document]:
    reader = PdfReader(str(file_path))
    documents = []

    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        cleaned = " ".join(text.split())

        if not cleaned.strip():
            # Try OCR if no text found (scanned image PDF)
            try:
                images = convert_from_path(str(file_path), first_page=i+1, last_page=i+1)
                if images:
                    ocr_text = pytesseract.image_to_string(images[0])
                    cleaned = " ".join(ocr_text.split())
            except Exception as e:
                print(f"OCR failed for {file_path.name} page {i+1}: {e}")

        if cleaned.strip():
            documents.append(
                Document(
                    page_content=cleaned,
                    metadata={"source": file_path.name, "page": i + 1}
                )
            )

    return documents


def split_documents(documents: List[Document]) -> List[Document]:
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.CHUNK_SIZE_CHARS,
        chunk_overlap=settings.CHUNK_OVERLAP_CHARS,
        length_function=len,
        separators=["\n\n", "\n", " ", ""]
    )
    return text_splitter.split_documents(documents)


def get_rag_chain():
    print("get_rag_chain called")

    llm = ChatOllama(model="llama3.2", temperature=0)
    print("LLM INITIALIZED")

    prompt = ChatPromptTemplate.from_template(
"""You are an Aviation Knowledge Assistant.

You MUST answer ONLY from the provided context.

STRICT RULE:
If the answer is NOT explicitly present in the context, respond EXACTLY with:
"This information is not available in the provided document(s)."

Do NOT guess.
Do NOT use prior knowledge.
Do NOT add extra information.

---------------------
Context:
{context}
---------------------

Question:
{question}

---------------------

Return in this format:

Answer:
<your answer>

Citations:
- <source>, Page <page>

"""
)

    chain = prompt | llm | StrOutputParser()
    print("CHAIN CREATED")
    return chain


class IngestResponse(BaseModel):
    message: str
    total_chunks: int
    total_pages: int


class QueryRequest(BaseModel):
    query: str
    debug: Optional[bool] = False
    source: Optional[str] = None  # Optional filename filter


class Citation(BaseModel):
    chunk_id: int
    source: str
    page: int
    score: float
    snippet: str


class QueryResponse(BaseModel):
    answer: Optional[str]
    grounded: bool
    citations: List[Citation]
    refusal_reason: Optional[str] = None
    debug_chunks: Optional[list] = None


@app.on_event("startup")
def startup():
    load_vectorstore()
    if _vectorstore is not None:
        print(f"Loaded FAISS vectorstore with {len(_documents)} documents.")
    else:
        print("No FAISS vectorstore loaded.")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ingest", response_model=IngestResponse)
async def ingest_pdfs(files: List[UploadFile] = File(...)):
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded")

    global _vectorstore, _documents


    all_docs = []
    total_chunks = 0

    for file in files:
        if not file.filename or not file.filename.lower().endswith(".pdf"):
            continue

        print(f"Processing file: {file.filename}")
        path = settings.UPLOAD_DIR / file.filename
        content = await file.read()
        path.write_bytes(content)

        docs = extract_pdf_text(path)
        print(f"  Extracted {len(docs)} pages from {file.filename}")
        chunks = split_documents(docs)
        print(f"  Split into {len(chunks)} chunks")

        for i, chunk in enumerate(chunks):
            print(f"    Chunk {i+1}/{len(chunks)}: {chunk.metadata}")

        all_docs.extend(chunks)
        total_chunks += len(chunks)

    if all_docs:
        if _vectorstore is None:
            _vectorstore = FAISS.from_documents(all_docs, get_embeddings())
        else:
            _vectorstore.add_documents(all_docs)

        _documents.extend(all_docs)
        save_vectorstore()

    return IngestResponse(
        message=f"Successfully ingested {total_chunks} chunks from {len(files)} files.",
        total_chunks=total_chunks,
        total_pages=len(all_docs)
    )


@app.post("/query", response_model=QueryResponse)
async def query(req: QueryRequest):
    if _vectorstore is None:
        return QueryResponse(
            answer=None,
            grounded=False,
            citations=[],
            refusal_reason="No documents ingested yet."
        )

    results = _vectorstore.similarity_search_with_score(
        req.query,
        k=settings.TOP_K
    )


    # Filter low-quality matches
    filtered_docs = [
        (doc, score) for doc, score in results if score < 1.5
    ]  # lower = better in FAISS

    # Optionally filter by source filename if provided
    if req.source:
        filtered_docs = [
            (doc, score) for doc, score in filtered_docs
            if doc.metadata.get('source') == req.source
        ]

    if not filtered_docs:
        return QueryResponse(
            answer="This information is not available in the provided document(s).",
            grounded=False,
            citations=[],
            debug_chunks=[]
        )

    relevant_docs = [doc for doc, _ in filtered_docs]

    if not relevant_docs:
        return QueryResponse(
            answer=None,
            grounded=False,
            citations=[],
            refusal_reason="No relevant documents found.",
            debug_chunks=[]
        )

    context = "\n\n".join(doc.page_content for doc in relevant_docs)

    chain = get_rag_chain()
    if chain is None:
        return QueryResponse(
            answer=None,
            grounded=False,
            citations=[],
            refusal_reason="RAG chain could not be initialized",
            debug_chunks=[]
        )

    try:
        answer = chain.invoke({
            "context": context,
            "question": req.query
        })

        citations = []
        for i, doc in enumerate(relevant_docs):
            source = doc.metadata.get("source", "unknown")
            page = doc.metadata.get("page", None)
            chunk_id = doc.metadata.get("chunk_id", i)
            snippet = doc.page_content[:200] + "..."
            if page:
                citations.append(Citation(
                    chunk_id=chunk_id,
                    source=source,
                    page=page,
                    score=max(0.0, 0.9 - i * 0.1),
                    snippet=snippet
                ))
            else:
                citations.append(Citation(
                    chunk_id=chunk_id,
                    source=source,
                    page=0,
                    score=max(0.0, 0.9 - i * 0.1),
                    snippet=snippet
                ))

        debug_chunks = None
        if req.debug:
            debug_chunks = [
                {
                    "chunk_id": doc.metadata.get("chunk_id", i),
                    "source": doc.metadata.get("source", "unknown"),
                    "page": doc.metadata.get("page", 0),
                    "snippet": doc.page_content[:200] + "..."
                }
                for i, doc in enumerate(relevant_docs[:3])
            ]

        return QueryResponse(
            answer=answer,
            grounded=True,
            citations=citations,
            debug_chunks=debug_chunks
        )

    except Exception as e:
        return QueryResponse(
            answer=None,
            grounded=False,
            citations=[],
            refusal_reason=f"Error generating answer: {str(e)}",
            debug_chunks=[]
        )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)







