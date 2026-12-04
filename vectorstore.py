import os
import hashlib
from typing import List, Optional, Dict, Any
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

from config import (
    CHROMA_PERSIST_DIR,
    EMBEDDING_MODEL_NAME,
    COLLECTION_NAME,
    TOP_K
)

# Singleton instances to prevent reloading weights on every call
_EMBEDDINGS_INSTANCE: Optional[HuggingFaceEmbeddings] = None
_VECTORSTORE_INSTANCE: Optional[Chroma] = None


def get_embedding_function() -> HuggingFaceEmbeddings:
    """
    Returns cached HuggingFace MiniLM embedding model (all-MiniLM-L6-v2).
    """
    global _EMBEDDINGS_INSTANCE
    if _EMBEDDINGS_INSTANCE is None:
        _EMBEDDINGS_INSTANCE = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL_NAME,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True}
        )
    return _EMBEDDINGS_INSTANCE


def get_vectorstore(persist_directory: Optional[str] = None) -> Chroma:
    """
    Initializes or returns cached Chroma DB instance with cosine similarity space.
    """
    global _VECTORSTORE_INSTANCE
    directory = persist_directory or CHROMA_PERSIST_DIR
    os.makedirs(directory, exist_ok=True)

    if _VECTORSTORE_INSTANCE is None or persist_directory is not None:
        embeddings = get_embedding_function()
        instance = Chroma(
            collection_name=COLLECTION_NAME,
            embedding_function=embeddings,
            persist_directory=directory,
            collection_metadata={"hnsw:space": "cosine"}
        )
        if persist_directory is None:
            _VECTORSTORE_INSTANCE = instance
        return instance

    return _VECTORSTORE_INSTANCE


def generate_chunk_id(doc: Document) -> str:
    """
    Generates a deterministic hash-based ID for a chunk.
    Ensures re-ingesting the exact same document updates in-place instead of duplicating.
    """
    source = doc.metadata.get("file_name", "unknown")
    chunk_idx = doc.metadata.get("chunk_index", 0)
    section = doc.metadata.get("section", "general")
    content_hash = hashlib.md5(doc.page_content.strip().encode("utf-8")).hexdigest()[:12]
    return f"{source}:{section}:{chunk_idx}:{content_hash}"


def add_documents_to_vectorstore(documents: List[Document], persist_directory: Optional[str] = None) -> Chroma:
    """
    Adds or updates chunked documents in Chroma DB using deterministic IDs.
    Prevents duplicate chunks on repeated ingestion.
    """
    vectorstore = get_vectorstore(persist_directory=persist_directory)
    if documents:
        ids = [generate_chunk_id(doc) for doc in documents]
        vectorstore.add_documents(documents, ids=ids)
    return vectorstore


def get_retriever(top_k: int = TOP_K, search_type: str = "mmr", persist_directory: Optional[str] = None):
    """
    Returns Chroma retriever.
    Uses MMR (Maximal Marginal Relevance) by default to prevent chunk clumping across candidates,
    fetching top 20 candidate chunks and selecting the top 5 most diverse and relevant.
    """
    vectorstore = get_vectorstore(persist_directory=persist_directory)
    if search_type == "mmr":
        return vectorstore.as_retriever(
            search_type="mmr",
            search_kwargs={"k": top_k, "fetch_k": 20, "lambda_mult": 0.5}
        )
    return vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": top_k}
    )


def get_indexed_candidates() -> List[str]:
    """
    Queries Chroma metadata and returns a sorted list of unique candidate names.
    """
    try:
        col = get_vectorstore()._collection
        res = col.get(include=["metadatas"])
        metas = res.get("metadatas", [])
        names = sorted(list(set(m.get("candidate_name") for m in metas if m and m.get("candidate_name"))))
        return names
    except Exception:
        return []


def get_indexed_documents_summary() -> List[Dict[str, Any]]:
    """
    Returns an aggregated summary of all indexed files, candidate names, and chunk counts.
    """
    try:
        col = get_vectorstore()._collection
        res = col.get(include=["metadatas"])
        metas = res.get("metadatas", [])
        summary: Dict[str, Dict[str, Any]] = {}
        for m in metas:
            if not m:
                continue
            fname = m.get("file_name", "unknown")
            cand = m.get("candidate_name", "unknown")
            if fname not in summary:
                summary[fname] = {"file_name": fname, "candidate_name": cand, "chunks": 0}
            summary[fname]["chunks"] += 1
        return list(summary.values())
    except Exception:
        return []


def delete_candidate(candidate_name: str) -> int:
    """
    Deletes all chunks belonging to a specific candidate.
    """
    try:
        col = get_vectorstore()._collection
        res = col.get(where={"candidate_name": candidate_name})
        ids = res.get("ids", [])
        if ids:
            col.delete(ids=ids)
        return len(ids)
    except Exception:
        return 0


def reset_collection() -> None:
    """
    Resets the collection for clean re-indexing if needed.
    """
    try:
        col = get_vectorstore()._collection
        ids = col.get().get("ids", [])
        if ids:
            col.delete(ids=ids)
    except Exception:
        pass
