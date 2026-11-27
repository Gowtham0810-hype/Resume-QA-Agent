import os
from typing import List, Optional
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

from config import (
    CHROMA_PERSIST_DIR,
    EMBEDDING_MODEL_NAME,
    COLLECTION_NAME,
    TOP_K
)


def get_embedding_function():
    """
    Returns HuggingFace MiniLM embedding model (all-MiniLM-L6-v2).
    """
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}  # Normalizing ensures true cosine similarity
    )


def get_vectorstore(persist_directory: Optional[str] = None) -> Chroma:
    """
    Initializes or connects to Chroma DB with cosine similarity space.
    """
    directory = persist_directory or CHROMA_PERSIST_DIR
    os.makedirs(directory, exist_ok=True)

    embeddings = get_embedding_function()
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=directory,
        collection_metadata={"hnsw:space": "cosine"}
    )


def add_documents_to_vectorstore(documents: List[Document], persist_directory: Optional[str] = None) -> Chroma:
    """
    Adds or updates chunked documents into Chroma DB.
    """
    vectorstore = get_vectorstore(persist_directory=persist_directory)
    if documents:
        vectorstore.add_documents(documents)
    return vectorstore


def get_retriever(top_k: int = TOP_K, persist_directory: Optional[str] = None):
    """
    Returns Chroma retriever configured for top 5 chunks via cosine similarity.
    """
    vectorstore = get_vectorstore(persist_directory=persist_directory)
    return vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": top_k}
    )
