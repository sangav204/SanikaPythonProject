import os
from pathlib import Path
import shutil
import tempfile
from typing import Any, Dict, List

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
import httpx
from pydantic import BaseModel

from backend.astra_db import save_chunks, search_similar
from backend.chunker import clean_mrn, extract_mrn, read_pdf_text, split_by_sections

ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(dotenv_path=ENV_PATH, override=True)

app = FastAPI(title="DMH Patient History Summarization API")

LITELLM_BASE_URL = os.getenv("LITELLM_BASE_URL", "http://localhost:4000").rstrip("/")
LITELLM_API_KEY = os.getenv("LITELLM_API_KEY", "")
MODEL_NAME = os.getenv("MODEL_NAME", "bedrock/amazon.nova-lite-v1:0")

SYSTEM_PROMPT = """You are a clinical record assistant.
Answer ONLY using the provided discharge summary context.
Do not guess, infer, or add external medical knowledge.
Preserve medication names, dosages, frequencies, and durations exactly as written.
If the answer is not in the provided context, reply with: Not found in records."""


class QueryRequest(BaseModel):
    mrn: str
    question: str


def call_nova_lite(prompt: str, context: str) -> str:
    headers = {"Content-Type": "application/json"}
    if LITELLM_API_KEY:
        headers["Authorization"] = f"Bearer {LITELLM_API_KEY}"

    payload = {
        "model": MODEL_NAME,
        "temperature": 0.1,
        "max_tokens": 3000,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion:\n{prompt}",
            },
        ],
    }

    with httpx.Client(timeout=60.0) as client:
        resp = client.post(f"{LITELLM_BASE_URL}/v1/chat/completions", json=payload, headers=headers)
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"].strip()


@app.get("/")
def root() -> Dict[str, str]:
    return {"status": "ok", "service": "DMH Clinical Intelligence API"}


@app.post("/api/upload")
async def upload_pdf(file: UploadFile = File(...), mrn: str = Form(default="")) -> Dict[str, Any]:
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    try:
        raw_text = read_pdf_text(tmp_path)
        if len(raw_text.strip()) < 50:
            raise HTTPException(status_code=422, detail="Could not extract readable text from PDF.")

        resolved_mrn = clean_mrn(mrn) if mrn.strip() else extract_mrn(raw_text)
        chunks = split_by_sections(raw_text)
        saved_count = save_chunks(resolved_mrn, chunks)

        return {
            "status": "indexed",
            "filename": file.filename,
            "mrn": resolved_mrn,
            "chunks_indexed": saved_count,
            "sections": [c["section"] for c in chunks],
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}") from exc
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


@app.post("/api/query")
def query_patient(req: QueryRequest) -> Dict[str, Any]:
    norm_mrn = clean_mrn(req.mrn)
    try:
        hits = search_similar(req.question, norm_mrn, top_k=3)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}") from exc

    if not hits:
        return {
            "mrn": norm_mrn,
            "answer": "Not found in records",
            "sources": [],
        }

    context_parts: List[str] = []
    sources: List[str] = []
    for h in hits:
        sec = h.get("section", "UNKNOWN")
        txt = h.get("text", "")
        sources.append(sec)
        context_parts.append(f"[{sec}]\n{txt}")

    context = "\n\n---\n\n".join(context_parts)
    try:
        answer = call_nova_lite(req.question, context)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"LLM error ({type(exc).__name__}): {exc}") from exc

    return {
        "mrn": norm_mrn,
        "answer": answer,
        "sources": sources,
    }