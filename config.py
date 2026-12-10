from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "output"
CHROMA_DIR = BASE_DIR / "chroma_db"

# Hocanın paylaştığı belge: SAÜ Ön Lisans ve Lisans Eğitim-Öğretim ve Sınav Yönetmeliği Uygulama Esasları
PDF_FILE = DATA_DIR / "SAU-EğitimÖğretimYönetmeliği.pdf"
MARKDOWN_FILE = OUTPUT_DIR / "SAU-EğitimÖğretimYönetmeliği.md"

OLLAMA_BASE_URL = "http://localhost:11434"
EMBEDDING_MODEL = "qwen3-embedding:0.6b"
LLM_MODEL = "llama3.2"

# cosine uzayı kullanıldığı için koleksiyon adı değişti (eski L2 koleksiyonuyla karışmasın)
CHROMA_COLLECTION_NAME = "sau_uygulama_esaslari"

# Madde bazlı parçalama: CHUNK_SIZE*1.3'ten kısa maddeler tek parça kalır
CHUNK_SIZE = 1500
CHUNK_OVERLAP = 200
TOP_K = 5

# Ollama'nın varsayılan bağlam penceresi (2048/4096 token) 5 parçaya yetmez;
# taşan kısım baştan kesilir ve en alakalı parça kaybolur.
LLM_NUM_CTX = 8192

# Qwen3-Embedding sorgulara talimat ön eki ister (dokümanlara eklenmez).
EMBEDDING_QUERY_INSTRUCTION = (
    "Given a question about a Turkish university regulation, "
    "retrieve the regulation passages that answer the question"
)

# Cosine mesafesi (0 = aynı, 2 = zıt). En yakın parça bu değerden uzaksa soru
# yönetmelik kapsamı dışında sayılır ve LLM'e gönderilmez.
RELEVANCE_THRESHOLD = 0.50
