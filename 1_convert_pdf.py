"""
Step 1: PDF -> Markdown Conversion using IBM Docling
Architecture block: [PDF Files] -> [Conversion (Docling)] -> [Markdown]
"""

import time
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from config import PDF_FILE, MARKDOWN_FILE, OUTPUT_DIR


def convert_pdf_to_markdown() -> None:
    if not PDF_FILE.exists():
        raise FileNotFoundError(f"PDF bulunamadı: {PDF_FILE}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[Docling] PDF dönüştürülüyor: {PDF_FILE.name}")
    start = time.time()

    pipeline_options = PdfPipelineOptions()
    pipeline_options.do_ocr = False
    pipeline_options.do_table_structure = True

    converter = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
        }
    )
    result = converter.convert(str(PDF_FILE))
    markdown_text = result.document.export_to_markdown()

    MARKDOWN_FILE.write_text(markdown_text, encoding="utf-8")
    elapsed = time.time() - start

    print(f"[Docling] Tamamlandı! Süre: {elapsed:.2f} sn")
    print(f"[Docling] Çıktı dosyası: {MARKDOWN_FILE}")
    print(
        f"[Docling] Toplam karakter: {len(markdown_text):,} | "
        f"Satır: {len(markdown_text.splitlines()):,}"
    )


if __name__ == "__main__":
    convert_pdf_to_markdown()
