import os
import uuid
import gradio as gr
from pathlib import Path

from config import DEFAULT_THREAD_ID, TOP_K
from ingestion import load_and_chunk_multiple_pdfs
from vectorstore import (
    add_documents_to_vectorstore,
    get_vectorstore,
    get_indexed_candidates,
    get_indexed_documents_summary,
    delete_candidate
)
from generate_sample_pdfs import generate_all_samples
from agent import RAGChatSystem
from logger import logger, get_recent_logs


# Global chat system instance
chat_system = RAGChatSystem(thread_id=str(uuid.uuid4()))


def format_index_status() -> str:
    candidates = get_indexed_candidates()
    docs = get_indexed_documents_summary()
    vs = get_vectorstore()
    total_chunks = vs._collection.count()

    cand_str = ", ".join(candidates) if candidates else "None"
    status_lines = [
        f"📊 Indexed Candidates: {cand_str}",
        f"📚 Total Documents: {len(docs)} | Total Chunks: {total_chunks}"
    ]
    for d in docs:
        status_lines.append(f"  • {d['file_name']} (Candidate: {d['candidate_name']}, Chunks: {d['chunks']})")
    return "\n".join(status_lines)


def ingest_files(file_objs):
    if not file_objs:
        return "⚠️ Please select at least one PDF file to upload.", format_index_status(), get_recent_logs()

    file_paths = []
    for f in file_objs:
        path_str = f.name if hasattr(f, "name") else str(f)
        if Path(path_str).suffix.lower() == ".pdf":
            file_paths.append(path_str)

    if not file_paths:
        return "⚠️ No valid PDF files selected.", format_index_status(), get_recent_logs()

    try:
        chunks = load_and_chunk_multiple_pdfs(file_paths)
        if not chunks:
            return "⚠️ No text could be extracted from the uploaded PDF(s).", format_index_status(), get_recent_logs()

        add_documents_to_vectorstore(chunks)
        msg = f"✅ Ingested {len(file_paths)} PDF(s) into {len(chunks)} section chunks with deterministic hash IDs."
        logger.info(f"[UI Ingestion] Successfully indexed {len(file_paths)} file(s), {len(chunks)} chunks.")
        return msg, format_index_status(), get_recent_logs()
    except Exception as e:
        logger.error(f"[UI Ingestion Error] {e}")
        return f"❌ Error ingesting PDFs: {str(e)}", format_index_status(), get_recent_logs()


def load_samples():
    sample_dir = Path("sample_data")
    generate_all_samples()
    chunks = load_and_chunk_multiple_pdfs([
        sample_dir / "resume_john_doe.pdf",
        sample_dir / "resume_jane_smith.pdf"
    ])
    add_documents_to_vectorstore(chunks)
    msg = f"✅ Ingested sample resumes (John Doe & Jane Smith) into {len(chunks)} structured section chunks."
    logger.info(f"[UI Sample Ingest] Ingested 2 sample resumes ({len(chunks)} chunks).")
    return msg, format_index_status(), get_recent_logs()


def remove_candidate(cand_name):
    if not cand_name or not cand_name.strip():
        return "⚠️ Please enter a candidate name to remove.", format_index_status(), get_recent_logs()
    deleted = delete_candidate(cand_name.strip())
    if deleted > 0:
        msg = f"🗑️ Removed {deleted} chunks for candidate '{cand_name}'."
        logger.info(f"[UI Deletion] Removed {deleted} chunks for candidate '{cand_name}'.")
    else:
        msg = f"⚠️ Candidate '{cand_name}' was not found in the index."
    return msg, format_index_status(), get_recent_logs()


def respond(message, history):
    if not message.strip():
        return "", history, get_recent_logs()

    try:
        response = chat_system.chat(message)
    except Exception as e:
        response = f"⚠️ Request failed or timed out: {str(e)}\n\n(Tip: Check provider in .env. Groq is currently fast and responsive.)"

    history = history or []
    history.append({"role": "user", "content": message})
    history.append({"role": "assistant", "content": response})
    return "", history, get_recent_logs()


def clear_history():
    global chat_system
    new_thread_id = str(uuid.uuid4())
    chat_system = RAGChatSystem(thread_id=new_thread_id)
    logger.info(f"[UI Reset] Conversation reset. New Thread ID: {new_thread_id[:8]}")
    return [], f"Conversation reset. New Thread ID: {new_thread_id[:8]}", get_recent_logs()


with gr.Blocks(title="LangGraph PDF & Resume RAG Chat") as demo:
    gr.Markdown(
        """
        # 📄 LangGraph PDF & Resume RAG Chat
        **Architecture**: PyMuPDF ➔ Section-Aware Chunking ➔ MiniLM Embeddings (`all-MiniLM-L6-v2`) ➔ ChromaDB (MMR Diversity Top 5) ➔ LangGraph Agent (Custom TypedDict State + Tools Loop)
        """
    )

    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### 1. Document Management & Index")
            file_input = gr.File(
                label="Select single or multiple PDF files",
                file_count="multiple",
                file_types=[".pdf"]
            )
            with gr.Row():
                ingest_btn = gr.Button("📥 Ingest Uploaded PDFs", variant="primary")
                sample_btn = gr.Button("📑 Load Sample Resumes")

            status_output = gr.Textbox(label="Operation Status", interactive=False, lines=2)
            index_status_box = gr.Textbox(label="Active Database Index", value=format_index_status, interactive=False, lines=4)

            with gr.Row():
                del_cand_input = gr.Textbox(label="Candidate to Delete", placeholder="e.g. John Doe", scale=3)
                del_btn = gr.Button("🗑️ Delete", scale=1)

            gr.Markdown("### 3. Live Activity & Diagnostic Logs")
            log_box = gr.Textbox(label="Agent & System Trace", value=get_recent_logs, interactive=False, lines=8)
            refresh_logs_btn = gr.Button("🔄 Refresh Logs")

            ingest_btn.click(ingest_files, inputs=[file_input], outputs=[status_output, index_status_box, log_box])
            sample_btn.click(load_samples, outputs=[status_output, index_status_box, log_box])
            del_btn.click(remove_candidate, inputs=[del_cand_input], outputs=[status_output, index_status_box, log_box])
            refresh_logs_btn.click(get_recent_logs, outputs=[log_box])

        with gr.Column(scale=2):
            gr.Markdown("### 2. Multi-Document & Resume Chat")
            chatbot = gr.Chatbot(label="Chat History", height=450)
            with gr.Row():
                msg_input = gr.Textbox(
                    placeholder="Ask a question (e.g., 'Who are the candidates?', 'Compare the skills of all candidates')...",
                    show_label=False,
                    scale=8
                )
                send_btn = gr.Button("Send", variant="primary", scale=1)

            with gr.Row():
                reset_btn = gr.Button("🔄 New Session / Clear History")
                session_status = gr.Textbox(label="Session", interactive=False, lines=1)

            send_btn.click(respond, inputs=[msg_input, chatbot], outputs=[msg_input, chatbot, log_box])
            msg_input.submit(respond, inputs=[msg_input, chatbot], outputs=[msg_input, chatbot, log_box])
            reset_btn.click(clear_history, outputs=[chatbot, session_status, log_box])


if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860, share=False)
