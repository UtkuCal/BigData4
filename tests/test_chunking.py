import importlib.util
from pathlib import Path

import pytest

from config import CHUNK_SIZE, MARKDOWN_FILE

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _load_ingest_module():
    path = PROJECT_ROOT / "2_ingest_chroma.py"
    spec = importlib.util.spec_from_file_location("ingest_chroma", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ingest = _load_ingest_module()


def test_clean_markdown_removes_page_numbers_and_image_placeholders():
    raw = (
        "12\n"
        "- 4\n"
        "<!-- image -->\n"
        "4. ç) Bölüm Başkanı: İlgili bölüm başkanını,\n\n\n\n"
        "MADDE 1 - (1) Metin.\n"
    )
    cleaned = ingest.clean_markdown(raw)
    assert "<!-- image -->" not in cleaned
    assert "\n12\n" not in f"\n{cleaned}\n"
    assert "- 4" not in cleaned
    assert "ç) Bölüm Başkanı: İlgili bölüm başkanını," in cleaned
    assert "\n\n\n" not in cleaned


def test_sentence_case_tail_separates_section_and_article_title():
    combined = "İtiraz, Ders Tanım ve Uygulamaları Derslerin yapılma ilkeleri"
    assert ingest._sentence_case_tail(combined) == "Derslerin yapılma ilkeleri"


def test_pop_trailing_title_extracts_plain_text_heading():
    lines = [
        "MADDE 4 - (7) Kayıtlar iptal edilir.",
        "",
        "Öğrenci katkı payı, öğrenim ücreti, kredi başı katkı payı",
    ]
    title = ingest._pop_trailing_title(lines)
    assert title == "Öğrenci katkı payı, öğrenim ücreti, kredi başı katkı payı"
    assert len(lines) == 2

    punctuated = ["MADDE 4 - (7) Kayıtlar iptal edilir."]
    assert ingest._pop_trailing_title(punctuated) == ""
    assert len(punctuated) == 1


def test_split_into_articles_binds_titles_and_sections_correctly():
    sample = (
        "## BİRİNCİ BÖLÜM Amaç ve Kapsam\n\n"
        "## Amaç\n\n"
        "MADDE 1 - (1) Amaç metni.\n\n"
        "Öğrenci katkı payı\n\n"
        "MADDE 2 - (1) Katkı payı metni.\n\n"
        "## DÖRDÜNCÜ BÖLÜM Derslerin Yapılma İlkeleri,\n\n"
        "## Sınavlar ve Uygulamalar Derslerin yapılma ilkeleri\n\n"
        "MADDE 17 - (1) Ders koordinatörü atanır.\n"
    )
    articles = ingest.split_into_articles(sample)
    assert [a.madde for a in articles] == ["MADDE 1", "MADDE 2", "MADDE 17"]
    assert articles[0].title == "Amaç"
    assert articles[0].bolum == "BİRİNCİ BÖLÜM"
    assert "## Amaç" not in articles[0].body

    assert articles[1].title == "Öğrenci katkı payı"
    assert "Öğrenci katkı payı" not in articles[0].body

    assert articles[2].title == "Derslerin yapılma ilkeleri"
    assert articles[2].bolum == "DÖRDÜNCÜ BÖLÜM"


def test_segments_keeps_table_with_intro_paragraph():
    body = (
        "MADDE 19 - (1) Genel giriş.\n\n"
        "Aşağıdaki tabloda notlar yer alır:\n"
        "| Harf | Katsayı |\n"
        "|------|---------|\n"
        "| AA   | 4.00    |\n\n"
        "(2) Devam fıkrası."
    )
    segs = ingest._segments(body)
    assert len(segs) == 3
    assert segs[0] == ("MADDE 19 - (1) Genel giriş.", False)
    assert segs[1][1] is True
    assert "Aşağıdaki tabloda notlar yer alır:" in segs[1][0]
    assert "| AA   | 4.00    |" in segs[1][0]
    assert segs[2] == ("(2) Devam fıkrası.", False)


def test_create_chunks_preserves_short_articles_and_tables():
    long_clause = "Bu uzun bir fıkra cümlesidir ve parçalama testini tetikler. " * 25
    table = "\n".join(
        ["| Harf | Puan | Katsayı |", "|---|---|---|"]
        + [f"| N{i:02d} | {50 + i} | 2.00 |" for i in range(15)]
    )
    sample = (
        "## BİRİNCİ BÖLÜM Genel\n\n"
        "## Kısa madde\n\n"
        "MADDE 1 - (1) Kısa içerik.\n\n"
        "## Uzun ve tablolu madde\n\n"
        f"MADDE 2 - (1) {long_clause}\n\n"
        f"(2) {long_clause}\n\n"
        f"Tablo açıklaması:\n{table}\n"
    )
    chunks = ingest.create_chunks(sample)
    m1_chunks = [c for c in chunks if c.metadata["madde"] == "MADDE 1"]
    m2_chunks = [c for c in chunks if c.metadata["madde"] == "MADDE 2"]

    assert len(m1_chunks) == 1
    assert m1_chunks[0].page_content.startswith("[MADDE 1 – Kısa madde | BİRİNCİ BÖLÜM]\n")
    assert "(bölüm " not in m1_chunks[0].page_content

    assert len(m2_chunks) > 1
    assert all(f"(bölüm {i}/{len(m2_chunks)})" in ch.page_content for i, ch in enumerate(m2_chunks, start=1))

    table_chunks = [c for c in m2_chunks if "| N00 |" in c.page_content]
    assert len(table_chunks) == 1
    assert "| N14 |" in table_chunks[0].page_content
    assert "Tablo açıklaması:" in table_chunks[0].page_content
    assert CHUNK_SIZE == 1500


@pytest.mark.skipif(not MARKDOWN_FILE.exists(), reason="Docling Markdown output not generated locally")
def test_real_markdown_regression_counts_and_known_titles():
    chunks = ingest.create_chunks(MARKDOWN_FILE.read_text(encoding="utf-8"))
    maddeler = {c.metadata["madde"] for c in chunks if c.metadata["madde"].startswith("MADDE")}
    assert len(maddeler) == 44
    assert len(chunks) == 70

    m5 = next(c for c in chunks if c.metadata["madde"] == "MADDE 5")
    m17 = next(c for c in chunks if c.metadata["madde"] == "MADDE 17")
    assert "katkı payı" in m5.metadata["baslik"].lower()
    assert m17.metadata["baslik"] == "Derslerin yapılma ilkeleri"
