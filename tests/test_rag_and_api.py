import json

from fastapi.testclient import TestClient

import server
from config import EMBEDDING_MODEL, LLM_MODEL, RELEVANCE_THRESHOLD
from rag_engine import RetrievedChunk, SAURagEngine, is_model_installed

client = TestClient(server.app)


def _sample_chunks() -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            chunk_id=46,
            madde="MADDE 22",
            bolum="DÖRDÜNCÜ BÖLÜM",
            source="SAU-EğitimÖğretimYönetmeliği.md",
            score=0.20941,
            content="[MADDE 22 – Sınav sonuçlarına itiraz | DÖRDÜNCÜ BÖLÜM]\nMADDE 22 - (1) 5 iş günü içinde dilekçeyle itiraz edilir.",
        ),
        RetrievedChunk(
            chunk_id=42,
            madde="MADDE 21",
            bolum="DÖRDÜNCÜ BÖLÜM",
            source="SAU-EğitimÖğretimYönetmeliği.md",
            score=0.42512,
            content="[MADDE 21 – Mazeret sınavı | DÖRDÜNCÜ BÖLÜM]\nMADDE 21 - (1) Mazeret başvuruları.",
        ),
    ]


class _FakeEngine:
    def __init__(self, chunks=None, answer="5 iş günü içinde itiraz edilir.", relevant=True, fail_stream=False):
        self._chunks = chunks if chunks is not None else _sample_chunks()
        self._answer = answer
        self._relevant = relevant
        self._fail_stream = fail_stream

    def count_vectors(self) -> int:
        return 70

    def is_relevant(self, chunks) -> bool:
        return self._relevant

    def ask(self, question: str, top_k: int | None = None):
        return self._answer, self._chunks

    def ask_stream(self, question: str, top_k: int | None = None):
        def _gen():
            yield "5 iş günü "
            if self._fail_stream:
                raise RuntimeError("mock ollama failure")
            yield "içinde itiraz edilir."

        return _gen(), self._chunks


# ---------- rag_engine unit tests ----------


def test_is_model_installed_matches_tagged_and_untagged_names():
    installed = ["qwen3-embedding:0.6b", "llama3.2:latest"]
    assert is_model_installed(installed, "qwen3-embedding:0.6b") is True
    assert is_model_installed(installed, "llama3.2") is True
    assert is_model_installed(installed, "qwen3-embedding:8b") is False
    assert is_model_installed(installed, "mistral") is False


def test_is_relevant_respects_threshold_boundary():
    engine = SAURagEngine.__new__(SAURagEngine)
    engine.relevance_threshold = 0.50

    assert engine.is_relevant([]) is False
    c_ok = _sample_chunks()[0]
    c_edge = RetrievedChunk(**{**c_ok.__dict__, "score": 0.50})
    c_far = RetrievedChunk(**{**c_ok.__dict__, "score": 0.501})

    assert engine.is_relevant([c_ok]) is True
    assert engine.is_relevant([c_edge]) is True
    assert engine.is_relevant([c_far]) is False


def test_format_context_reverses_order_and_omits_source_numbers():
    chunks = _sample_chunks()
    ctx = SAURagEngine._format_context(chunks)
    parts = ctx.split("\n\n---\n\n")

    assert len(parts) == 2
    assert parts[0].startswith("[MADDE 21")
    assert parts[1].startswith("[MADDE 22")
    assert "KAYNAK 1" not in ctx


# ---------- FastAPI endpoint tests ----------


def test_index_serves_html():
    res = client.get("/")
    assert res.status_code == 200
    assert "text/html" in res.headers["content-type"]
    assert "SAÜ Yönetmelik" in res.text


def test_status_endpoint_reports_models_and_vectors(monkeypatch):
    monkeypatch.setattr(server, "check_ollama_status", lambda: (True, [EMBEDDING_MODEL, f"{LLM_MODEL}:latest"]))
    monkeypatch.setattr(server, "get_engine", lambda t, thr: _FakeEngine())

    res = client.get("/api/status")
    assert res.status_code == 200
    data = res.json()
    assert data["ollama"] is True
    assert data["embedding_installed"] is True
    assert data["llm_installed"] is True
    assert data["vectors"] == 70
    assert data["defaults"]["threshold"] == RELEVANCE_THRESHOLD


def test_ask_returns_503_when_ollama_unreachable(monkeypatch):
    monkeypatch.setattr(server, "check_ollama_status", lambda: (False, []))
    res = client.post("/api/ask", json={"question": "Devam zorunluluğu kaçtır?"})
    assert res.status_code == 503
    assert "Ollama" in res.json()["detail"]


def test_ask_returns_503_when_required_model_missing(monkeypatch):
    monkeypatch.setattr(server, "check_ollama_status", lambda: (True, [f"{LLM_MODEL}:latest"]))
    res = client.post("/api/ask", json={"question": "Devam zorunluluğu kaçtır?"})
    assert res.status_code == 503
    assert EMBEDDING_MODEL in res.json()["detail"]


def test_ask_validation_rejects_short_question():
    res = client.post("/api/ask", json={"question": "a"})
    assert res.status_code == 422


def test_ask_returns_answer_relevance_and_rounded_sources(monkeypatch):
    monkeypatch.setattr(server, "check_ollama_status", lambda: (True, [EMBEDDING_MODEL, f"{LLM_MODEL}:latest"]))
    monkeypatch.setattr(server, "get_engine", lambda t, thr: _FakeEngine())

    res = client.post("/api/ask", json={"question": "Sınav itiraz süresi kaç gündür?"})
    assert res.status_code == 200
    data = res.json()
    assert data["relevant"] is True
    assert "5 iş günü" in data["answer"]
    assert len(data["sources"]) == 2
    assert data["sources"][0]["madde"] == "MADDE 22"
    assert data["sources"][0]["score"] == 0.2094


def test_ask_stream_emits_ndjson_events_in_order(monkeypatch):
    monkeypatch.setattr(server, "check_ollama_status", lambda: (True, [EMBEDDING_MODEL, f"{LLM_MODEL}:latest"]))
    monkeypatch.setattr(server, "get_engine", lambda t, thr: _FakeEngine())

    res = client.post("/api/ask/stream", json={"question": "Sınav itiraz süresi kaç gündür?"})
    assert res.status_code == 200
    assert "application/x-ndjson" in res.headers["content-type"]

    events = [json.loads(line) for line in res.text.strip().splitlines()]
    assert events[0]["type"] == "sources"
    assert events[0]["relevant"] is True
    assert [e["text"] for e in events if e["type"] == "token"] == ["5 iş günü ", "içinde itiraz edilir."]
    assert events[-1] == {"type": "done"}


def test_ask_stream_emits_error_event_on_generator_failure(monkeypatch):
    monkeypatch.setattr(server, "check_ollama_status", lambda: (True, [EMBEDDING_MODEL, f"{LLM_MODEL}:latest"]))
    monkeypatch.setattr(server, "get_engine", lambda t, thr: _FakeEngine(fail_stream=True))

    res = client.post("/api/ask/stream", json={"question": "Sınav itiraz süresi kaç gündür?"})
    assert res.status_code == 200

    events = [json.loads(line) for line in res.text.strip().splitlines()]
    types = [e["type"] for e in events]
    assert types == ["sources", "token", "error", "done"]
    assert "mock ollama failure" in events[2]["message"]
