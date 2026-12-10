"""
Step 2: Chunking (LangChain) + Embedding (Qwen3 via Ollama) + VectorDB Ingestion (ChromaDB)
Architecture block: [Markdown] -> [Chunking (LangChain)] -> [Embedding (qwen3-embedding)] -> [ChromaDB]

Parçalama stratejisi (madde bazlı):
  1. Docling Markdown'u temizlenir (yalnız sayfa numaraları, resim yer tutucuları).
  2. Metin MADDE sınırlarından bölünür; madde başlığı ("Ders başarı notu") ve bölüm
     başlığı bir önceki maddeye değil, ait olduğu maddeye eklenir.
  3. Kısa maddeler tek parça kalır. Uzun maddeler LangChain RecursiveCharacterTextSplitter
     ile fıkra/paragraf sınırlarından bölünür; tablolar hiçbir zaman ortadan bölünmez ve
     kendisini tanıtan cümleyle aynı parçada kalır.
  4. Her parçanın başına "[MADDE 19 – Ders başarı notu | DÖRDÜNCÜ BÖLÜM]" etiketi eklenir;
     bu hem embedding kalitesini artırır hem de LLM'in doğru madde numarasını vermesini sağlar.
"""

import re
import shutil
import time
from dataclasses import dataclass, field

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import (
    MARKDOWN_FILE,
    CHROMA_DIR,
    CHROMA_COLLECTION_NAME,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
)

# "MADDE 19 –", "## MADDE 8 -(1)", "- MADDE 1 3 –" (PDF'te bölünmüş rakam) gibi tüm biçimler
MADDE_START_RE = re.compile(
    r"^\s*(?:#+\s*)?(?:[-*]\s+)?MADDE\s+(\d(?:\s?\d)?)\s*[-–—]", re.IGNORECASE
)
BOLUM_RE = re.compile(
    r"(BİRİNCİ|İKİNCİ|ÜÇÜNCÜ|DÖRDÜNCÜ|BEŞİNCİ|ALTINCI|YEDİNCİ)\s+BÖLÜM", re.IGNORECASE
)
PAGE_NUMBER_LINE_RE = re.compile(r"^\s*(?:[-*]\s*)?\d{1,3}\s*$")
# Docling bazen sayfa numarasını bir sonraki satırın başına "9. " gibi liste numarası
# olarak yapıştırır; ardından küçük harfle devam eden cümle geliyorsa bu bir sayfa numarasıdır.
PAGE_NUMBER_PREFIX_RE = re.compile(r"^(\s*)\d{1,3}\.\s+(?=[a-zçğıöşü])", re.MULTILINE)
TABLE_LINE_RE = re.compile(r"^\s*\|")


def clean_markdown(text: str) -> str:
    lines = []
    for line in text.splitlines():
        if PAGE_NUMBER_LINE_RE.match(line):
            continue
        if line.strip() == "<!-- image -->":
            continue
        lines.append(line.rstrip())
    cleaned = "\n".join(lines)
    cleaned = PAGE_NUMBER_PREFIX_RE.sub(r"\1", cleaned)
    return re.sub(r"\n{3,}", "\n\n", cleaned)


def _strip_heading(line: str) -> str:
    return re.sub(r"^\s*#+\s*", "", line).strip()


def _sentence_case_tail(text: str) -> str:
    """'İtiraz, Ders Tanım ve Uygulamaları Derslerin yapılma ilkeleri' -> 'Derslerin yapılma ilkeleri'.
    Bölüm başlıkları Her Kelimesi Büyük, madde başlıkları cümle düzenindedir; son
    'Büyük + küçük' kelime geçişinden itibaren olan kısım madde başlığıdır."""
    words = text.split()
    for i in range(len(words) - 2, -1, -1):
        if words[i][:1].isupper() and words[i + 1][:1].islower():
            return " ".join(words[i:])
    return text


def _title_from_headings(pending: list[str]) -> str:
    texts = [_strip_heading(h) for h in pending]
    for idx in range(len(texts) - 1, -1, -1):
        text = texts[idx]
        if BOLUM_RE.search(text):
            continue
        # Docling bölüm başlığının devam satırını madde başlığıyla birleştirmişse ayır
        if idx > 0 and texts[idx - 1].rstrip().endswith(","):
            text = _sentence_case_tail(text)
        return text
    return ""


TITLE_LINE_EXCLUDE_RE = re.compile(r"^\s*(?:[-*|#(\d]|[a-zçğıöşü]\))")


def _pop_trailing_title(lines: list[str]) -> str:
    """Docling bazı madde başlıklarını başlık (##) olarak değil düz metin olarak, önceki
    maddenin sonuna yazar. Sondaki noktasız kısa satır bir sonraki maddenin başlığıdır."""
    for i in range(len(lines) - 1, -1, -1):
        line = lines[i].strip()
        if not line:
            continue
        if (
            3 <= len(line) <= 90
            and line[0].isupper()
            and not line.endswith((".", ":", ";"))
            and not any(ch.isdigit() for ch in line)
            and not TITLE_LINE_EXCLUDE_RE.match(line)
        ):
            del lines[i]
            return line
        return ""
    return ""


@dataclass
class Article:
    madde: str
    title: str
    bolum: str
    lines: list[str] = field(default_factory=list)

    @property
    def label(self) -> str:
        head = self.madde if not self.title else f"{self.madde} – {self.title}"
        return f"[{head} | {self.bolum}]"

    @property
    def body(self) -> str:
        return "\n".join(self.lines).strip()


def split_into_articles(markdown_text: str) -> list[Article]:
    """Markdown'u MADDE sınırlarından böler; başlıkları doğru maddeye bağlar."""
    articles: list[Article] = []
    current = Article(madde="Giriş", title="", bolum="Genel")
    current_bolum = "Genel"
    pending_headings: list[str] = []  # bir sonraki maddeye ait olabilecek başlık satırları

    def flush_pending_into_current() -> None:
        current.lines.extend(pending_headings)
        pending_headings.clear()

    for line in markdown_text.splitlines():
        stripped = line.strip()
        if not stripped:
            if not pending_headings:
                current.lines.append("")
            continue

        m = MADDE_START_RE.match(line)
        if m:
            number = m.group(1).replace(" ", "")
            title = _title_from_headings(pending_headings)
            if not title and current.madde != "Giriş":
                title = _pop_trailing_title(current.lines)
            if current.body:
                articles.append(current)
            # Başlık satırları gövdeye eklenmez: madde/bölüm bilgisi zaten parça etiketinde
            current = Article(madde=f"MADDE {number}", title=title, bolum=current_bolum)
            pending_headings.clear()
            current.lines.append(_strip_heading(line) if stripped.startswith("#") else line)
            continue

        if stripped.startswith("#"):
            bolum_match = BOLUM_RE.search(stripped)
            if bolum_match:
                current_bolum = bolum_match.group(0).upper()
            pending_headings.append(line)
            continue

        # Normal metin: bekleyen başlıklar mevcut maddeye ait (madde içi alt başlık)
        flush_pending_into_current()
        current.lines.append(line)

    flush_pending_into_current()
    if current.body:
        articles.append(current)
    return articles


def _segments(body: str) -> list[tuple[str, bool]]:
    """Gövdeyi (metin, tablo_mu) segmentlerine ayırır. Tablonun hemen öncesindeki
    paragraf (tabloyu tanıtan cümle) tabloyla aynı segmente alınır."""
    segments: list[tuple[str, bool]] = []
    buf: list[str] = []
    table: list[str] = []
    for line in body.splitlines():
        if TABLE_LINE_RE.match(line):
            table.append(line)
            continue
        if table:
            intro = []
            while buf and buf[-1].strip():
                intro.insert(0, buf.pop())
            if "\n".join(buf).strip():
                segments.append(("\n".join(buf).strip(), False))
            segments.append(("\n".join(intro + table).strip(), True))
            buf, table = [], []
        buf.append(line)
    if table:
        intro = []
        while buf and buf[-1].strip():
            intro.insert(0, buf.pop())
        if "\n".join(buf).strip():
            segments.append(("\n".join(buf).strip(), False))
        segments.append(("\n".join(intro + table).strip(), True))
    elif "\n".join(buf).strip():
        segments.append(("\n".join(buf).strip(), False))
    return segments


def create_chunks(markdown_text: str) -> list[Document]:
    """Madde bazlı parçalama; uzun maddeler LangChain ile fıkra sınırlarından bölünür."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n(", "\n\n", "\n", ". ", " ", ""],
        keep_separator=True,
    )

    documents: list[Document] = []
    chunk_id = 0
    for article in split_into_articles(clean_markdown(markdown_text)):
        body = article.body
        if len(body) <= int(CHUNK_SIZE * 1.3):
            pieces = [body]
        else:
            # Önce çok küçük segmentleri (tablolar arasındaki kısa metinler) komşusuna ekle;
            # LangChain'in ürettiği parçalar overlap içerdiği için onlar birleştirilmez.
            segments: list[str] = []
            for text, _ in _segments(body):
                if segments and (len(text) < 200 or len(segments[-1]) < 200):
                    segments[-1] = f"{segments[-1]}\n{text}"
                else:
                    segments.append(text)
            pieces = []
            for text in segments:
                if any(TABLE_LINE_RE.match(line) for line in text.splitlines()):
                    pieces.append(text)  # tablo içeren segment asla bölünmez
                elif len(text) <= int(CHUNK_SIZE * 1.3):
                    pieces.append(text)
                else:
                    pieces.extend(p.strip() for p in splitter.split_text(text) if p.strip())

        for part_no, piece in enumerate(pieces, start=1):
            chunk_id += 1
            suffix = f" (bölüm {part_no}/{len(pieces)})" if len(pieces) > 1 else ""
            documents.append(
                Document(
                    page_content=f"{article.label}{suffix}\n{piece}",
                    metadata={
                        "source": MARKDOWN_FILE.name,
                        "chunk_id": chunk_id,
                        "bolum": article.bolum,
                        "madde": article.madde,
                        "baslik": article.title,
                    },
                )
            )
    return documents


def ingest_to_chromadb(reset: bool = True) -> None:
    # Ağır importlar burada: create_chunks Ollama/Chroma olmadan test edilebilsin
    from langchain_chroma import Chroma
    from config import EMBEDDING_MODEL, OLLAMA_BASE_URL
    from rag_engine import build_embeddings, check_ollama_status, is_model_installed

    if not MARKDOWN_FILE.exists():
        raise FileNotFoundError(
            f"Markdown dosyası bulunamadı: {MARKDOWN_FILE}\n"
            "Önce 'python 1_convert_pdf.py' komutunu çalıştırın."
        )

    print(f"[LangChain] Markdown okunuyor: {MARKDOWN_FILE.name}")
    markdown_text = MARKDOWN_FILE.read_text(encoding="utf-8")

    chunks = create_chunks(markdown_text)
    maddeler = sorted({c.metadata["madde"] for c in chunks if c.metadata["madde"].startswith("MADDE")},
                      key=lambda s: int(s.split()[1]))
    print(f"[LangChain] {len(maddeler)} madde bulundu, toplam {len(chunks)} parça (chunk) oluşturuldu.")

    ollama_ok, models = check_ollama_status()
    if not ollama_ok:
        raise SystemExit(
            f"[Ollama] Sunucuya ulaşılamadı: {OLLAMA_BASE_URL}\n"
            "Mevcut veritabanına dokunulmadı. Ayrı bir terminalde 'ollama serve' "
            "çalıştırın (veya arka plan için: nohup ollama serve > /tmp/ollama.log 2>&1 &)."
        )
    if not is_model_installed(models, EMBEDDING_MODEL):
        raise SystemExit(
            f"[Ollama] Embedding modeli yüklü değil: {EMBEDDING_MODEL}\n"
            f"Mevcut veritabanına dokunulmadı. Önce modeli indirin: 'ollama pull {EMBEDDING_MODEL}'"
        )

    if reset and CHROMA_DIR.exists():
        print(f"[ChromaDB] Eski veritabanı temizleniyor: {CHROMA_DIR}")
        shutil.rmtree(CHROMA_DIR)

    embeddings = build_embeddings()
    start = time.time()
    print(f"[ChromaDB] Vektörleştirme ve veritabanına kayıt başlıyor ({len(chunks)} parça)...")
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=CHROMA_COLLECTION_NAME,
        persist_directory=str(CHROMA_DIR),
        collection_metadata={"hnsw:space": "cosine"},
    )

    elapsed = time.time() - start
    count = vectorstore._collection.count()
    print(f"[ChromaDB] Tamamlandı! Süre: {elapsed:.2f} sn")
    print(f"[ChromaDB] Kaydedilen vektör sayısı: {count}")
    print(f"[ChromaDB] Veritabanı dizini: {CHROMA_DIR}")


if __name__ == "__main__":
    ingest_to_chromadb(reset=True)
