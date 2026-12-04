import os
import re
from pathlib import Path
from typing import List, Union, Dict
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Prefer PyMuPDFLoader for high-speed robust extraction; fallback to PyPDFLoader
try:
    from langchain_community.document_loaders import PyMuPDFLoader as PDFLoader
except ImportError:
    from langchain_community.document_loaders import PyPDFLoader as PDFLoader

# Chunk size safe for all-MiniLM-L6-v2 (256 token limit: ~750 chars is ~150-180 tokens)
SECTION_CHUNK_SIZE = 750
SECTION_CHUNK_OVERLAP = 150

KNOWN_SECTIONS = [
    "Professional Summary",
    "Summary",
    "Technical Skills",
    "Skills",
    "Work Experience",
    "Experience",
    "Employment History",
    "Education",
    "Projects",
    "Certifications",
    "Achievements"
]


def derive_candidate_name(file_name: str, first_page_text: str = "") -> str:
    """
    Derives candidate or document name from the filename or the first line of the first page.
    e.g., 'resume_john_doe.pdf' -> 'John Doe'
    """
    base_name = Path(file_name).stem
    clean_name = re.sub(r'^(resume[_\-\s]*|cv[_\-\s]*)', '', base_name, flags=re.IGNORECASE)
    clean_name = clean_name.replace('_', ' ').replace('-', ' ').strip().title()

    if clean_name:
        return clean_name

    if first_page_text:
        lines = [line.strip() for line in first_page_text.splitlines() if line.strip()]
        if lines:
            return lines[0][:50]

    return base_name


def split_text_into_sections(page_text: str) -> Dict[str, str]:
    """
    Splits page text into logical resume sections based on markdown/heading patterns.
    """
    lines = page_text.splitlines()
    sections: Dict[str, List[str]] = {}
    current_section = "General Profile"

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue

        # Check for markdown headers or known resume section headers
        matched_section = None
        if stripped.startswith("## ") or stripped.startswith("# "):
            matched_section = stripped.lstrip("#").strip().title()
        else:
            for s in KNOWN_SECTIONS:
                if re.match(rf"^{re.escape(s)}[\s:]*$", stripped, re.IGNORECASE):
                    matched_section = s.title()
                    break

        if matched_section:
            current_section = matched_section
            if current_section not in sections:
                sections[current_section] = []
        else:
            sections.setdefault(current_section, []).append(stripped)

    return {k: "\n".join(v) for k, v in sections.items() if v}


def load_and_chunk_pdf(file_path: Union[str, Path]) -> List[Document]:
    """
    Loads a single PDF using PyMuPDFLoader, extracts structured sections,
    enriches metadata (candidate, section, page, file), and produces chunks safe for MiniLM.
    """
    file_path = Path(file_path).resolve()
    if not file_path.exists():
        raise FileNotFoundError(f"PDF file not found: {file_path}")

    loader = PDFLoader(str(file_path))
    raw_pages = loader.load()

    if not raw_pages:
        return []

    file_name = file_path.name
    first_page_text = raw_pages[0].page_content if raw_pages else ""
    candidate_name = derive_candidate_name(file_name, first_page_text)

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=SECTION_CHUNK_SIZE,
        chunk_overlap=SECTION_CHUNK_OVERLAP,
        separators=["\n\n", "\n", "; ", ". ", " ", ""]
    )

    enriched_docs = []
    chunk_counter = 0

    for page in raw_pages:
        page_num = page.metadata.get("page", 0) + 1  # 1-indexed page
        page_text = page.page_content.strip()
        if not page_text:
            continue

        sections = split_text_into_sections(page_text)
        for section_title, section_body in sections.items():
            sub_chunks = text_splitter.split_text(section_body)
            for sub_chunk in sub_chunks:
                # Prepend contextual header preserving Candidate, Section, Source, and Page
                header = (
                    f"[Source: {file_name} | Candidate: {candidate_name} | "
                    f"Section: {section_title} | Page: {page_num}]"
                )
                full_content = f"{header}\n{sub_chunk}"

                metadata = {
                    "source": str(file_path),
                    "file_name": file_name,
                    "candidate_name": candidate_name,
                    "section": section_title,
                    "page": page_num,
                    "chunk_index": chunk_counter
                }
                enriched_docs.append(Document(page_content=full_content, metadata=metadata))
                chunk_counter += 1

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
