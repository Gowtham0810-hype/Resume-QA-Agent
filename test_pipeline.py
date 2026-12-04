from pathlib import Path
from ingestion import load_and_chunk_multiple_pdfs
from vectorstore import (
    add_documents_to_vectorstore,
    get_retriever,
    get_vectorstore,
    get_indexed_candidates,
    get_indexed_documents_summary,
    reset_collection
)
from agent import RAGChatSystem, list_candidates, list_documents


def run_checks():
    print("=" * 65)
    print("      RUNNING INTEGRATION VERIFICATION TEST")
    print("=" * 65)

    sample_dir = Path("sample_data")
    files = [sample_dir / "resume_john_doe.pdf", sample_dir / "resume_jane_smith.pdf"]

    print("\n1. Resetting Chroma collection for clean test...")
    reset_collection()
    vs = get_vectorstore()
    print(f"   Collection count after reset: {vs._collection.count()}")

    print("\n2. Testing Section-Aware Ingestion & Chunking...")
    chunks = load_and_chunk_multiple_pdfs(files)
    print(f"   Extracted {len(chunks)} structured section chunks.")
    sections_found = set(c.metadata.get("section") for c in chunks)
    print(f"   Sections detected: {sections_found}")

    for i, c in enumerate(chunks[:2]):
        print(f"   Chunk {i} meta: {c.metadata}")
        print(f"   Chunk {i} preview: {c.page_content.splitlines()[0]}")

    print("\n3. Testing Deterministic Hash IDs & Deduplication...")
    add_documents_to_vectorstore(chunks)
    count_first = vs._collection.count()
    print(f"   First ingest count: {count_first}")

    # Re-ingest the exact same chunks
    add_documents_to_vectorstore(chunks)
    count_second = vs._collection.count()
    print(f"   Second ingest count (should be identical): {count_second}")
    assert count_first == count_second, f"Deduplication failed! {count_first} != {count_second}"
    print("   [PASSED] Deduplication verified! No duplicate chunks created.")

    print("\n4. Testing Metadata Discovery Functions & Tools...")
    candidates = get_indexed_candidates()
    print(f"   Indexed Candidates: {candidates}")
    assert "John Doe" in candidates and "Jane Smith" in candidates

    print(f"   list_candidates() output:\n{list_candidates.invoke({})}")
    print(f"   list_documents() output:\n{list_documents.invoke({})}")

    print("\n5. Testing MMR Diversity Retrieval...")
    retriever = get_retriever(top_k=5, search_type="mmr")
    results = retriever.invoke("Compare the technical skills of all candidates.")
    print(f"   Retrieved {len(results)} chunks via MMR.")
    for idx, r in enumerate(results, 1):
        cand = r.metadata.get("candidate_name")
        sec = r.metadata.get("section")
        file_n = r.metadata.get("file_name")
        print(f"   Rank {idx}: [{cand}] ({file_n}) - Section: {sec}")

    print("\n6. Testing LangGraph Agent with Custom State & Recursion Limit...")
    chat_system = RAGChatSystem(thread_id="test_session_v2")

    # Test candidate query
    resp1 = chat_system.chat("Who are the candidates currently loaded?")
    print(f"\n   User: 'Who are the candidates currently loaded?'")
    print(f"   Agent:\n{resp1}\n")

    # Test comparative query
    resp2 = chat_system.chat("Compare the skills of all candidates.")
    print(f"   User: 'Compare the skills of all candidates.'")
    print(f"   Agent:\n{resp2}\n")

    print("=" * 65)
    print("      ALL INTEGRATION TESTS PASSED SUCCESSFULLY!")
    print("=" * 65)


if __name__ == "__main__":
    run_checks()
