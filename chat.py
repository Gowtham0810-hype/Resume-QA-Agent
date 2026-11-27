import sys
from pathlib import Path
from config import DEFAULT_THREAD_ID, TOP_K
from ingestion import load_and_chunk_multiple_pdfs, load_and_chunk_pdf
from vectorstore import add_documents_to_vectorstore, get_vectorstore
from generate_sample_pdfs import generate_all_samples
from agent import RAGChatSystem


def ensure_ready():
    sample_dir = Path("sample_data")
    if not (sample_dir / "resume_john_doe.pdf").exists():
        generate_all_samples()

    # Check if vectorstore is populated
    vs = get_vectorstore()
    count = vs._collection.count()
    if count == 0:
        print("[Notice] Vector database is empty. Auto-ingesting sample resumes...")
        chunks = load_and_chunk_multiple_pdfs([
            sample_dir / "resume_john_doe.pdf",
            sample_dir / "resume_jane_smith.pdf"
        ])
        add_documents_to_vectorstore(chunks)
        print(f"[Success] Indexed {len(chunks)} chunks into Chroma DB.\n")


def main():
    print("=" * 65)
    print("       LangGraph PDF & Resume RAG Chat System")
    print("=" * 65)
    print("Commands:")
    print("  /upload <path1> [path2] ... : Ingest single or multiple PDF files")
    print("  /sample                     : Ingest sample resumes (John Doe & Jane Smith)")
    print("  /new                        : Start a fresh conversation session")
    print("  /exit or /quit              : Exit the chat")
    print("=" * 65)

    ensure_ready()

    session_id = DEFAULT_THREAD_ID
    chat_system = RAGChatSystem(thread_id=session_id)

    print(f"[Active Session: {session_id}] Ready! Type your question below:\n")

    session_counter = 1
    while True:
        try:
            user_input = input("User > ").strip()
            if not user_input:
                continue

            if user_input.lower() in ["/exit", "/quit", "exit", "quit"]:
                print("Goodbye!")
                break

            if user_input.startswith("/upload"):
                parts = user_input.split()[1:]
                if not parts:
                    print("Usage: /upload <path/to/pdf1> [path/to/pdf2 ...]")
                    continue

                valid_paths = []
                for p in parts:
                    path_obj = Path(p.strip("\"'"))
                    if path_obj.exists() and path_obj.suffix.lower() == ".pdf":
                        valid_paths.append(path_obj)
                    else:
                        print(f"[Error] File not found or not a PDF: {p}")

                if valid_paths:
                    print(f"Ingesting {len(valid_paths)} PDF(s)...")
                    chunks = load_and_chunk_multiple_pdfs(valid_paths)
                    add_documents_to_vectorstore(chunks)
                    print(f"[Success] Added {len(chunks)} chunks to Chroma DB.")
                continue

            if user_input.startswith("/sample"):
                sample_dir = Path("sample_data")
                generate_all_samples()
                chunks = load_and_chunk_multiple_pdfs([
                    sample_dir / "resume_john_doe.pdf",
                    sample_dir / "resume_jane_smith.pdf"
                ])
                add_documents_to_vectorstore(chunks)
                print(f"[Success] Ingested sample resumes ({len(chunks)} chunks).")
                continue

            if user_input.startswith("/new"):
                session_counter += 1
                session_id = f"session_{session_counter}"
                chat_system = RAGChatSystem(thread_id=session_id)
                print(f"[Started new conversation session: {session_id}]")
                continue

            print("\nAssistant > ", end="", flush=True)
            response = chat_system.chat(user_input)
            print(response + "\n")

        except KeyboardInterrupt:
            print("\nExiting...")
            break
        except Exception as e:
            print(f"\n[Error] {e}\n")


if __name__ == "__main__":
    main()
