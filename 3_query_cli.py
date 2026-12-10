"""
Step 3 (CLI): Interactive or single-shot RAG Q&A via Terminal
Usage:
  python 3_query_cli.py
  python 3_query_cli.py --question "Tek ders sınavına kimler girebilir?" --show-sources
"""

import argparse
from config import EMBEDDING_MODEL, LLM_MODEL, OLLAMA_BASE_URL, TOP_K
from rag_engine import SAURagEngine, check_ollama_status, is_model_installed


def print_sources(chunks) -> None:
    print("\n--- ChromaDB'den Getirilen Kaynak Parçalar ---")
    for i, ch in enumerate(chunks, start=1):
        preview = ch.content.replace("\n", " ")[:220]
        print(f"[{i}] {ch.madde} ({ch.bolum}) | Chunk #{ch.chunk_id} | Mesafe: {ch.score:.4f}")
        print(f"    {preview}...")


def main() -> None:
    parser = argparse.ArgumentParser(description="SAÜ Yönetmelik RAG CLI")
    parser.add_argument("-q", "--question", type=str, help="Tek seferlik soru")
    parser.add_argument("-k", "--top-k", type=int, default=TOP_K, help="Getirilecek parça sayısı")
    parser.add_argument("--show-sources", action="store_true", help="Kaynak parçaları göster")
    args = parser.parse_args()

    ollama_ok, models = check_ollama_status()
    if not ollama_ok:
        raise SystemExit(
            f"[Ollama] Sunucuya ulaşılamadı: {OLLAMA_BASE_URL}\n"
            "Ayrı bir terminalde 'ollama serve' çalıştırdıktan sonra tekrar deneyin."
        )
    missing = [m for m in (EMBEDDING_MODEL, LLM_MODEL) if not is_model_installed(models, m)]
    if missing:
        pulls = " && ".join(f"ollama pull {m}" for m in missing)
        raise SystemExit(f"[Ollama] Eksik model(ler): {', '.join(missing)}\nİndirmek için: {pulls}")

    engine = SAURagEngine(top_k=args.top_k)
    print(f"RAG Motoru hazır! (ChromaDB'de {engine.count_vectors()} vektör yüklü)")

    if args.question:
        print(f"\nSoru: {args.question}\n")
        print("Cevap: ", end="", flush=True)
        stream, chunks = engine.ask_stream(args.question, top_k=args.top_k)
        for token in stream:
            print(token, end="", flush=True)
        print()
        if args.show_sources:
            print_sources(chunks)
        return

    print("Çıkmak için 'exit' veya 'q' yazın.\n")
    while True:
        try:
            question = input("Soru > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGörüşmek üzere!")
            break

        if not question:
            continue
        if question.lower() in {"exit", "quit", "q", "cikis", "çıkış"}:
            print("Görüşmek üzere!")
            break

        print("\nCevap:\n", end="", flush=True)
        stream, chunks = engine.ask_stream(question, top_k=args.top_k)
        for token in stream:
            print(token, end="", flush=True)
        print("\n")
        if args.show_sources:
            print_sources(chunks)
            print()


if __name__ == "__main__":
    main()
