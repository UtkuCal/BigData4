"""
Step 3 (Web API + UI): FastAPI backend + tek sayfalık HTML arayüz
Architecture block: [Query] -> [Embedding] -> [ChromaDB] -> [LLM (llama3.2)] -> [Response]

Çalıştırma:
  uvicorn server:app --port 8000
  Arayüz : http://localhost:8000
  API    : http://localhost:8000/docs (Swagger)
"""

import json
from functools import lru_cache
from pathlib import Path
from typing import Iterator

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from config import (
    CHROMA_DIR,
    EMBEDDING_MODEL,
    LLM_MODEL,
    MARKDOWN_FILE,
    PDF_FILE,
    RELEVANCE_THRESHOLD,
    TOP_K,
)
from rag_engine import SAURagEngine, check_ollama_status, is_model_installed

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(
    title="SAÜ Yönetmelik RAG-AI API",
    description="SWE 307 Big Data — Project 4: Docling • LangChain • Qwen3-Embedding • ChromaDB • Ollama (Llama 3.2)",
    version="1.0",
)


@app.exception_handler(Exception)
async def _unhandled(_: Request, exc: Exception) -> JSONResponse:
    """Her hata JSON olarak döner; arayüz gerçek mesajı gösterebilir."""
    return JSONResponse(status_code=500, content={"detail": f"{type(exc).__name__}: {exc}"})


class AskRequest(BaseModel):
    question: str = Field(..., min_length=2, examples=["Tek ders sınavına kimler girebilir?"])
    top_k: int = Field(TOP_K, ge=1, le=10)
    temperature: float = Field(0.1, ge=0.0, le=1.0)
    threshold: float = Field(RELEVANCE_THRESHOLD, ge=0.0, le=2.0)


@lru_cache(maxsize=8)
def get_engine(temperature: float, threshold: float) -> SAURagEngine:
    return SAURagEngine(temperature=temperature, relevance_threshold=threshold)


def reset_engines() -> None:
    """2_ingest_chroma.py sunucu açıkken veritabanını yeniden yazarsa, bu süreçteki
    Chroma istemcisi eski (silinmiş) dosyayı görmeye devam eder. Önbelleği temizleyip
    yeni bağlantı kurar."""
    get_engine.cache_clear()
    try:
        from chromadb.api.client import SharedSystemClient

        SharedSystemClient.clear_system_cache()
    except Exception:
        pass


def _sources_payload(chunks) -> list[dict]:
    return [
        {
            "chunk_id": ch.chunk_id,
            "madde": ch.madde,
            "bolum": ch.bolum,
            "score": round(ch.score, 4),
            "content": ch.content,
        }
        for ch in chunks
    ]


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/status")
def status() -> dict:
    """Mimari bileşenlerin durumu (arayüzdeki 'Sistem Durumu' paneli)."""
    ollama_ok, models = check_ollama_status()
    vectors = None
    if CHROMA_DIR.exists() and ollama_ok:
        try:
            vectors = get_engine(0.1, RELEVANCE_THRESHOLD).count_vectors()
            if vectors == 0:
                reset_engines()
                vectors = get_engine(0.1, RELEVANCE_THRESHOLD).count_vectors()
        except Exception:
            reset_engines()
            vectors = None
    return {
        "pdf": PDF_FILE.exists(),
        "markdown": MARKDOWN_FILE.exists(),
        "chromadb": CHROMA_DIR.exists(),
        "ollama": ollama_ok,
        "embedding_model": EMBEDDING_MODEL,
        "embedding_installed": is_model_installed(models, EMBEDDING_MODEL),
        "llm_model": LLM_MODEL,
        "llm_installed": is_model_installed(models, LLM_MODEL),
        "vectors": vectors,
        "defaults": {"top_k": TOP_K, "temperature": 0.1, "threshold": RELEVANCE_THRESHOLD},
    }


@app.post("/api/ask")
def ask(req: AskRequest) -> dict:
    """Tek seferde cevap (Swagger / curl ile test için)."""
    engine = _engine_or_503(req)
    answer, chunks = engine.ask(req.question, top_k=req.top_k)
    return {
        "question": req.question,
        "answer": answer,
        "relevant": engine.is_relevant(chunks),
        "sources": _sources_payload(chunks),
    }


@app.post("/api/ask/stream")
def ask_stream(req: AskRequest) -> StreamingResponse:
    """NDJSON akışı: önce {"type":"sources"}, sonra {"type":"token"}..., en son {"type":"done"}."""
    engine = _engine_or_503(req)
    stream, chunks = engine.ask_stream(req.question, top_k=req.top_k)

    def _events() -> Iterator[str]:
        yield json.dumps(
            {"type": "sources", "relevant": engine.is_relevant(chunks), "sources": _sources_payload(chunks)},
            ensure_ascii=False,
        ) + "\n"
        try:
            for token in stream:
                yield json.dumps({"type": "token", "text": token}, ensure_ascii=False) + "\n"
        except Exception as exc:  # Ollama yanıt vermezse arayüze bildir
            yield json.dumps({"type": "error", "message": str(exc)}, ensure_ascii=False) + "\n"
        yield json.dumps({"type": "done"}) + "\n"

    return StreamingResponse(_events(), media_type="application/x-ndjson")


def _engine_or_503(req: AskRequest) -> SAURagEngine:
    ollama_ok, models = check_ollama_status()
    if not ollama_ok:
        raise HTTPException(status_code=503, detail="Ollama sunucusuna ulaşılamıyor. Ayrı bir terminalde 'ollama serve' ile başlatın.")
    missing = [m for m in (EMBEDDING_MODEL, LLM_MODEL) if not is_model_installed(models, m)]
    if missing:
        pulls = " && ".join(f"ollama pull {m}" for m in missing)
        raise HTTPException(
            status_code=503,
            detail=f"Eksik Ollama modeli: {', '.join(missing)}. İndirmek için: {pulls}",
        )
    key = (round(req.temperature, 2), round(req.threshold, 2))
    try:
        engine = get_engine(*key)
        if engine.count_vectors() == 0:
            reset_engines()
            engine = get_engine(*key)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    if engine.count_vectors() == 0:
        raise HTTPException(
            status_code=503,
            detail="ChromaDB boş. 'python 2_ingest_chroma.py' çalıştırın, bittikten sonra sunucuyu yeniden başlatın.",
        )
    return engine
