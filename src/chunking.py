import pymupdf4llm
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

# Structure-Aware Recursive Chunking:
def structure_aware_recursive_chunking():
    # Parse the PDF into Structured Markdown
    md_text = pymupdf4llm.to_markdown("./data/rp4.pdf", use_ocr=False)

    # Two-Stage Recursive Chunking
    # 1. logical structures
    # document hierarchy to split on
    headers_to_split_on = [
        ("#", "Title"),
        ("##", "Section"),
        ("###", "Subsection"),
    ]

    markdown_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=headers_to_split_on,
        strip_headers=False,
    )
    header_splits = markdown_splitter.split_text(md_text)

    # 2. recursively by size
    recursive_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    final_chunks = recursive_splitter.split_documents(header_splits)
    return final_chunks