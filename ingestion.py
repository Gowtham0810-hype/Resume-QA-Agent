import os
import re
from pathlib import Path
from typing import List, Union
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from config import CHUNK_SIZE, CHUNK_OVERLAP


def derive_candidate_name(file_name: str, first_page_text: str = "") -> str:
    """
    Derives candidate or document name from the filename or the first line of the first page.
    e.g., 'resume_john_doe.pdf' -> 'John Doe'
    """
    base_name = Path(file_name).stem
    # Clean common prefixes like 'resume_', 'cv_', etc.
    clean_name = re.sub(r'^(resume[_\-\s]*|cv[_\-\s]*)', '', base_name, flags=re.IGNORECASE)
    clean_name = clean_name.replace('_', ' ').replace('-', ' ').strip().title()

    if clean_name:
        return clean_name

    # Fallback to first line of text if available
    if first_page_text:
        lines = [line.strip() for line in first_page_text.splitlines() if line.strip()]
        if lines:
            return lines[0][:50]

    return base_name


def load_and_chunk_pdf(file_path: Union[str, Path]) -> List[Document]:
    """
    Loads a single PDF using PyPDFLoader, enriches metadata with candidate/document info,
    and splits into fixed chunks of size 1000 with 200 overlap.
    """
    file_path = Path(file_path).resolve()
    if not file_path.exists():
        raise FileNotFoundError(f"PDF file not found: {file_path}")

    loader = PyPDFLoader(str(file_path))
    raw_pages = loader.load()

    if not raw_pages:
        return []

    file_name = file_path.name
    first_page_text = raw_pages[0].page_content if raw_pages else ""
    candidate_name = derive_candidate_name(file_name, first_page_text)

    # Initialize fixed recursive character text splitter
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""]
    )

    enriched_docs = []
    for page in raw_pages:
        page_num = page.metadata.get("page", 0) + 1  # 1-indexed page
        page_text = page.page_content.strip()
        if not page_text:
            continue

        # Split current page
        chunks = text_splitter.split_text(page_text)
        for chunk_idx, chunk in enumerate(chunks):
            # Prepend context header to ensure candidate identity is preserved across multi-resume queries
            header = f"[Source: {file_name} | Candidate: {candidate_name} | Page: {page_num}]"
            full_content = f"{header}\n{chunk}"

            metadata = {
                "source": str(file_path),
                "file_name": file_name,
                "candidate_name": candidate_name,
                "page": page_num,
                "chunk_index": chunk_idx
            }
            enriched_docs.append(Document(page_content=full_content, metadata=metadata))

    return enriched_docs


def load_and_chunk_multiple_pdfs(file_paths: List[Union[str, Path]]) -> List[Document]:
    """
    Processes multiple PDF files (e.g. multiple resumes) and returns all chunked documents.
    """
    all_chunks: List[Document] = []
    for path in file_paths:
        chunks = load_and_chunk_pdf(path)
        all_chunks.extend(chunks)
    return all_chunks
