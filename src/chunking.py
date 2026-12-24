import logging
import re
from pathlib import Path
from typing import Any

import pymupdf4llm
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"


def _clean_section_title(raw_title: str) -> str:
    cleaned = re.sub(r"[*_`]+", "", raw_title)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned or "Body"


def _clean_markdown_text(text: str) -> str:
    # Preserve hyphens before digits (e.g., "gpt-4o-\n2024-05-13")
    text = re.sub(r"([A-Za-z0-9])-\s*\n\s*(\d)", r"\1-\2", text)
    # Rejoin prose words broken across lines (e.g., "asso-\nciated")
    text = re.sub(r"([A-Za-z])-\s*\n\s*([a-z])", r"\1\2", text)
    return text.strip()


def structure_aware_recursive_chunking(
    pdf_path: str | Path,
    chunk_size: int = 1500,
    chunk_overlap: int = 150,
) -> list[dict[str, Any]]:
    path = Path(pdf_path)

    pages = pymupdf4llm.to_markdown(
        str(path),
        page_chunks=True,
        use_ocr=False,
    )

    headers_to_split_on = [
        ("#", "Title"),
        ("##", "Section"),
        ("###", "Subsection"),
        ("####", "Subsubsection"),
    ]
    markdown_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=headers_to_split_on,
        strip_headers=False,
    )
    recursive_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks: list[dict[str, Any]] = []
    chunk_idx = 0
    active_section = "Body"

    for fallback_page, page_info in enumerate(pages, start=1):
        meta_info = page_info.get("metadata") or {}
        page_num = meta_info.get("page_number")
        if page_num is None:
            page_num = meta_info.get("page", fallback_page)
        page_num = int(page_num)

        md_text = _clean_markdown_text(page_info.get("text", ""))
        if not md_text:
            logger.warning("Empty text on %s page %d (possibly scanned PDF).", path.name, page_num)
            continue

        header_splits = markdown_splitter.split_text(md_text)
        final_splits = recursive_splitter.split_documents(header_splits)

        for doc in final_splits:
            text = doc.page_content.strip()
            if not text:
                continue

            meta = doc.metadata
            raw_section = (
                meta.get("Subsubsection")
                or meta.get("Subsection")
                or meta.get("Section")
                or meta.get("Title")
            )
            if raw_section:
                section_title = _clean_section_title(raw_section)
                active_section = section_title
            else:
                section_title = active_section

            chunks.append(
                {
                    "id": f"{path.stem}_c{chunk_idx}",
                    "text": text,
                    "source_file": path.name,
                    "section_title": section_title,
                    "page": page_num,
                    "chunk_index": chunk_idx,
                }
            )
            chunk_idx += 1

    return chunks


def load_and_chunk_folder(
    folder: str | Path = DEFAULT_DATA_DIR,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> list[dict[str, Any]]:
    folder_path = Path(folder)
    pdfs = sorted(folder_path.glob("*.pdf"))
    if not pdfs:
        logger.warning("No PDF files found in %s", folder_path)
        return []

    all_chunks: list[dict[str, Any]] = []
    for pdf in pdfs:
        all_chunks.extend(
            structure_aware_recursive_chunking(
                pdf,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
        )
    return all_chunks