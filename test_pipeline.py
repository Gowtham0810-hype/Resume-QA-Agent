from pathlib import Path
from ingestion import load_and_chunk_multiple_pdfs
from vectorstore import add_documents_to_vectorstore, get_retriever, get_vectorstore
from agent import create_rag_graph, RAGChatSystem


def run_checks():
    sample_dir = Path("sample_data")
    files = [sample_dir / "resume_john_doe.pdf", sample_dir / "resume_jane_smith.pdf"]

    print("1. Testing Ingestion & Chunking...")
    chunks = load_and_chunk_multiple_pdfs(files)
    print(f"   Extracted {len(chunks)} chunks.")
    for i, c in enumerate(chunks[:2]):
        print(f"   Chunk {i} metadata: {c.metadata}")
        print(f"   Chunk {i} preview:\n{c.page_content[:120]}...\n")

    print("2. Testing Chroma DB storage with Cosine space...")
    vs = add_documents_to_vectorstore(chunks)
    print(f"   Total items in collection: {vs._collection.count()}")

    print("3. Testing Retriever (top_k=5 via cosine similarity)...")
    retriever = get_retriever(top_k=5)
    results = retriever.invoke("What Kafka experience does John Doe have?")
    print(f"   Retrieved {len(results)} chunks.")
    for i, r in enumerate(results[:2]):
        meta = r.metadata
        print(f"   Result {i} Source: {meta.get('file_name')} | Candidate: {meta.get('candidate_name')} | Page: {meta.get('page')}")

    print("\n4. Testing LangGraph Compilation & Agent with MemorySaver checkpointer...")
    chat_system = RAGChatSystem(thread_id="test_thread_1")
    print("   Graph compiled successfully!")
    response = chat_system.chat("Hello, tell me what documents you have.")
    print(f"   Agent response: {response}")

    print("\nALL PIPELINE CHECKS PASSED SUCCESSFULLY!")


if __name__ == "__main__":
    run_checks()
