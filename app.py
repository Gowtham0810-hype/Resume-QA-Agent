import os
import uuid
import gradio as gr
from pathlib import Path

from config import DEFAULT_THREAD_ID, TOP_K
from ingestion import load_and_chunk_multiple_pdfs
from vectorstore import add_documents_to_vectorstore, get_vectorstore
from generate_sample_pdfs import generate_all_samples
from agent import RAGChatSystem


# Global chat system instance
chat_system = RAGChatSystem(thread_id=str(uuid.uuid4()))


def ingest_files(file_objs):
    if not file_objs:
        return "⚠️ Please select at least one PDF file to upload."

    file_paths = []
    for f in file_objs:
        # Handles both Gradio file objects or path strings
        path_str = f.name if hasattr(f, "name") else str(f)
        if Path(path_str).suffix.lower() == ".pdf":
            file_paths.append(path_str)

    if not file_paths:
        return "⚠️ No valid PDF files selected."

    try:
        chunks = load_and_chunk_multiple_pdfs(file_paths)
        if not chunks:
            return "⚠️ No text could be extracted from the uploaded PDF(s)."

        add_documents_to_vectorstore(chunks)
        vs = get_vectorstore()
        total_count = vs._collection.count()
        return f"✅ Successfully ingested {len(file_paths)} PDF(s) into {len(chunks)} chunks! (Total chunks in vector store: {total_count})"
    except Exception as e:
        return f"❌ Error ingesting PDFs: {str(e)}"


def load_samples():
    sample_dir = Path("sample_data")
    generate_all_samples()
    chunks = load_and_chunk_multiple_pdfs([
        sample_dir / "resume_john_doe.pdf",
        sample_dir / "resume_jane_smith.pdf"
    ])
    add_documents_to_vectorstore(chunks)
    vs = get_vectorstore()
    total_count = vs._collection.count()
    return f"✅ Ingested 2 sample resumes (John Doe & Jane Smith) into {len(chunks)} chunks! (Total chunks: {total_count})"


def respond(message, history):
    if not message.strip():
        return "", history

    try:
        response = chat_system.chat(message)
    except Exception as e:
        response = f"Error during generation: {str(e)}"

    history = history or []
    history.append({"role": "user", "content": message})
    history.append({"role": "assistant", "content": response})
    return "", history


def clear_history():
    global chat_system
    new_thread_id = str(uuid.uuid4())
    chat_system = RAGChatSystem(thread_id=new_thread_id)
    return [], f"Conversation reset. New Thread ID: {new_thread_id[:8]}"


with gr.Blocks(title="LangGraph PDF & Resume RAG Chat") as demo:
    gr.Markdown(
        """
        # 📄 LangGraph PDF & Resume RAG Chat
        **Architecture**: PyPDFLoader ➔ Fixed Chunking (1000/200) ➔ MiniLM Embeddings (`all-MiniLM-L6-v2`) ➔ ChromaDB (Cosine similarity top 5) ➔ LangGraph Agent (InMemorySaver + RetrieverTool loop)
        """
    )

    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### 1. Upload & Ingest Documents")
            file_input = gr.File(
                label="Select single or multiple PDF files",
                file_count="multiple",
                file_types=[".pdf"]
            )
            ingest_btn = gr.Button("📥 Ingest Uploaded PDFs", variant="primary")
            sample_btn = gr.Button("📑 Load Sample Resumes (John Doe & Jane Smith)")
            status_output = gr.Textbox(label="Ingestion Status", interactive=False, lines=3)

            ingest_btn.click(ingest_files, inputs=[file_input], outputs=[status_output])
            sample_btn.click(load_samples, outputs=[status_output])

        with gr.Column(scale=2):
            gr.Markdown("### 2. Multi-Document & Resume Chat")
            chatbot = gr.Chatbot(label="Chat History", height=450)
            with gr.Row():
                msg_input = gr.Textbox(
                    placeholder="Ask a question about the uploaded PDFs (e.g., 'Compare the experience of John Doe and Jane Smith')...",
                    show_label=False,
                    scale=8
                )
                send_btn = gr.Button("Send", variant="primary", scale=1)

            with gr.Row():
                reset_btn = gr.Button("🔄 New Session / Clear History")
                session_status = gr.Textbox(label="Session", interactive=False, lines=1)

            send_btn.click(respond, inputs=[msg_input, chatbot], outputs=[msg_input, chatbot])
            msg_input.submit(respond, inputs=[msg_input, chatbot], outputs=[msg_input, chatbot])
            reset_btn.click(clear_history, outputs=[chatbot, session_status])


if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860, share=False)
