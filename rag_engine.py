"""
RAG Query Engine:
Architecture block: [Query] -> [Embedding (qwen3-embedding)] -> [VectorDB (ChromaDB)] -> [LLM (llama3.2)] -> [Response]
"""

from dataclasses import dataclass
from typing import Iterator

import requests
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama, OllamaEmbeddings

from config import (
    CHROMA_DIR,
    CHROMA_COLLECTION_NAME,
    OLLAMA_BASE_URL,
    EMBEDDING_MODEL,
    EMBEDDING_QUERY_INSTRUCTION,
    LLM_MODEL,
    LLM_NUM_CTX,
    RELEVANCE_THRESHOLD,
    TOP_K,
)


NOT_FOUND_MESSAGE = (
    "Bu soru, Eğitim-Öğretim ve Sınav Yönetmeliği Uygulama Esasları kapsamında görünmüyor; "
    "belgede bununla ilgili bir hüküm bulamadım."
)

SYSTEM_PROMPT = """Sen Sakarya Üniversitesi Ön Lisans ve Lisans Eğitim-Öğretim ve Sınav Yönetmeliği Uygulama Esasları hakkında soruları cevaplayan bir asistansın.

Kurallar:
1. YALNIZCA kullanıcının mesajındaki kaynak parçalara dayan. Kendi bilgini ekleme.
2. Her parçanın başında [MADDE n – başlık | BÖLÜM] etiketi vardır. Madde numarasını SADECE bu etiketten al ve cevapta belirt.
3. Önce sorunun kısa cevabını ver, gerekirse şartları madde madde sırala. Kaynak metni olduğu gibi kopyalama.
4. Sayıları, yüzdeleri, süreleri ve katsayıları kaynaktaki haliyle aktar.
5. Sorunun konusu kaynaklarda açıkça geçmiyorsa başka bir maddeyi bu konuya uyarlama; sadece "Verilen yönetmelik parçalarında bu bilgi bulunamadı." yaz.
6. Soruyu tekrar etme. Sadece Türkçe yaz."""

USER_TEMPLATE = """Kaynak parçalar (en alakalısı en sonda):

{context}

Soru: {question}"""

# Küçük modeller kurallardan çok örneklere uyar. Örnekler gerçek sohbet turları olarak
# verilir; böylece model cevabın yalnızca cevap metninden oluştuğunu görür.
# (Örnek konular test sorularıyla örtüşmeyecek şekilde seçildi.)
FEW_SHOT = [
    (
        "human",
        "Kaynak parçalar (en alakalısı en sonda):\n\n"
        "[MADDE 40 – Kayıt Dondurma | YEDİNCİ BÖLÜM]\n"
        "MADDE 40 – (2) Kayıt dondurulan dönem eğitim süresinden sayılmaz.\n\n"
        "Soru: Kaydımı dondurduğum dönem öğrenim süreme sayılır mı?",
    ),
    ("ai", "Hayır. Madde 40'a göre kayıt dondurulan dönem eğitim süresinden sayılmaz."),
    (
        "human",
        "Kaynak parçalar (en alakalısı en sonda):\n\n"
        "[MADDE 4 – Yeni kayıt | İKİNCİ BÖLÜM]\n"
        "MADDE 4 – (2) Yeni kayda hak kazananlar, ÖSYM tarafından belirlenen tarihlerde kayıtlarını yaptırırlar.\n\n"
        "Soru: Spor salonu üyeliği ne zaman başlıyor?",
    ),
    ("ai", "Verilen yönetmelik parçalarında bu bilgi bulunamadı."),
]

PROMPT_TEMPLATE = ChatPromptTemplate.from_messages(
    [("system", SYSTEM_PROMPT), *FEW_SHOT, ("human", USER_TEMPLATE)]
)


class QwenQueryEmbeddings(OllamaEmbeddings):
    """Qwen3-Embedding, sorgularda 'Instruct: ...\\nQuery: ...' ön eki ister.
    Dokümanlar ön eksiz gömülür (embed_documents değişmez)."""

    query_instruction: str = EMBEDDING_QUERY_INSTRUCTION

    def embed_query(self, text: str) -> list[float]:
        return super().embed_query(f"Instruct: {self.query_instruction}\nQuery: {text}")


def build_embeddings() -> QwenQueryEmbeddings:
    print(f"[Ollama] Embedding modeli: {EMBEDDING_MODEL} ({OLLAMA_BASE_URL})")
    return QwenQueryEmbeddings(model=EMBEDDING_MODEL, base_url=OLLAMA_BASE_URL)


@dataclass
class RetrievedChunk:
    chunk_id: int
    madde: str
    bolum: str
    source: str
    score: float  # cosine mesafesi: küçük = daha alakalı
    content: str


def check_ollama_status() -> tuple[bool, list[str]]:
    """Check if Ollama server is reachable and return installed model names."""
    try:
        resp = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=3)
        resp.raise_for_status()
        models = [m.get("name", "") for m in resp.json().get("models", [])]
        return True, models
    except Exception:
        return False, []


def is_model_installed(models: list[str], model_name: str) -> bool:
    """Return True if an Ollama model name (with or without tag) is installed."""
    return any(m == model_name or m.split(":")[0] == model_name for m in models)


class SAURagEngine:
    def __init__(
        self,
        top_k: int = TOP_K,
        temperature: float = 0.1,
        relevance_threshold: float = RELEVANCE_THRESHOLD,
    ) -> None:
        if not CHROMA_DIR.exists():
            raise FileNotFoundError(
                f"ChromaDB dizini bulunamadı: {CHROMA_DIR}\n"
                "Önce 'python 2_ingest_chroma.py' komutunu çalıştırın."
            )

        self.top_k = top_k
        self.temperature = temperature
        self.relevance_threshold = relevance_threshold
        self.embeddings = build_embeddings()
        self.vectorstore = Chroma(
            collection_name=CHROMA_COLLECTION_NAME,
            embedding_function=self.embeddings,
            persist_directory=str(CHROMA_DIR),
            collection_metadata={"hnsw:space": "cosine"},
        )
        self.llm = ChatOllama(
            model=LLM_MODEL,
            base_url=OLLAMA_BASE_URL,
            temperature=temperature,
            num_ctx=LLM_NUM_CTX,
        )

    def count_vectors(self) -> int:
        return self.vectorstore._collection.count()

    def retrieve(self, question: str, top_k: int | None = None) -> list[RetrievedChunk]:
        k = self.top_k if top_k is None else top_k
        results = self.vectorstore.similarity_search_with_score(question, k=k)
        chunks: list[RetrievedChunk] = []
        for doc, distance in results:
            meta = doc.metadata or {}
            chunks.append(
                RetrievedChunk(
                    chunk_id=int(meta.get("chunk_id", 0)),
                    madde=str(meta.get("madde", "Bilinmiyor")),
                    bolum=str(meta.get("bolum", "Genel")),
                    source=str(meta.get("source", "")),
                    score=float(distance),
                    content=doc.page_content,
                )
            )
        return chunks

    def is_relevant(self, chunks: list[RetrievedChunk]) -> bool:
        return bool(chunks) and chunks[0].score <= self.relevance_threshold

    @staticmethod
    def _format_context(chunks: list[RetrievedChunk]) -> str:
        # Küçük modeller bağlamın ortasını kaçırma eğiliminde: en alakalı parça
        # soruya en yakın yere (en sona) konur.
        # Parçalar numaralandırılmaz: "KAYNAK 5" gibi numaralar küçük modelde
        # madde numarasıyla karışıyor. Her parça zaten [MADDE n ...] etiketiyle başlar.
        return "\n\n---\n\n".join(ch.content for ch in reversed(chunks))

    def _messages(self, question: str, chunks: list[RetrievedChunk]):
        return PROMPT_TEMPLATE.format_messages(
            context=self._format_context(chunks), question=question
        )

    def ask(self, question: str, top_k: int | None = None) -> tuple[str, list[RetrievedChunk]]:
        chunks = self.retrieve(question, top_k=top_k)
        if not self.is_relevant(chunks):
            return NOT_FOUND_MESSAGE, chunks
        response = self.llm.invoke(self._messages(question, chunks))
        return str(response.content), chunks

    def ask_stream(
        self, question: str, top_k: int | None = None
    ) -> tuple[Iterator[str], list[RetrievedChunk]]:
        chunks = self.retrieve(question, top_k=top_k)

        if not self.is_relevant(chunks):
            def _not_found() -> Iterator[str]:
                yield NOT_FOUND_MESSAGE
            return _not_found(), chunks

        messages = self._messages(question, chunks)

        def _gen() -> Iterator[str]:
            for token in self.llm.stream(messages):
                if token.content:
                    yield str(token.content)

        return _gen(), chunks
