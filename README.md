# Minimal LangGraph RAG Chat & Resume Analysis System

A minimal, production-grade Retrieval-Augmented Generation (RAG) system built with **LangGraph**, **ChromaDB**, and **Sentence Transformers (MiniLM)** that supports single or multiple PDF uploads (such as resumes) with conversational memory and an automated **RAGAS** evaluation test suite.

---

## 🏗️ Architecture & Flow

```mermaid
flowchart TD
    A[Uploaded PDF Files / Resumes] --> B[PyPDFLoader Extraction]
    B --> C[Metadata Enrichment<br/>Candidate Name, Doc ID, Page]
    C --> D[Fixed Chunking<br/>size=1000, overlap=200]
    D --> E[MiniLM Embedding Model<br/>sentence-transformers/all-MiniLM-L6-v2]
    E --> F[ChromaDB Vector Store<br/>Cosine Similarity Space]
    
    subgraph LangGraph Agent Loop
        G[User Query + InMemorySaver] --> H[Agent Node: LLM]
        H --> I{tools_condition}
        I -- Tool Call --> J[RetrieverTool<br/>Top 5 Chunks via Cosine Sim]
        J --> H
        I -- Final Response --> K[Assistant Answer]
    end
    
    F -. Retrieved Chunks .-> J
```

---

## 🌟 Key Features

1. **Text Extraction**: Uses `PyPDFLoader` for reliable per-page text extraction from single or multiple PDFs.
2. **Fixed Chunking**: `RecursiveCharacterTextSplitter` configured with `chunk_size=1000` and `chunk_overlap=200`.
3. **MiniLM Vector Embeddings**: Embeds chunks locally via `sentence-transformers/all-MiniLM-L6-v2` (384-dimensional dense vectors, normalized for true cosine similarity).
4. **ChromaDB Storage**: Stored with `collection_metadata={"hnsw:space": "cosine"}`.
5. **Top 5 Retrieval**: Configured retriever returns `k=5` chunks ranked by cosine similarity.
6. **Multi-Resume Metadata Tagging**:
   - Each chunk is enriched with `candidate_name`, `file_name`, `page`, and `chunk_index`.
   - Chunks are contextualized with a header (`[Source: ... | Candidate: ... | Page: ...]`) so cross-candidate comparison queries (e.g. *"Compare John Doe and Jane Smith"*) never lose entity attribution.
7. **LangGraph Agent Loop**:
   - Uses `create_retriever_tool` alone as the agent's tool.
   - Dynamic tool-calling loop (`agent` ➔ `tools_condition` ➔ `tools` ➔ `agent` ➔ `END`).
   - `MemorySaver` (InMemorySaver checkpointer) preserves conversation history across turns using `thread_id`.
8. **RAGAS Evaluation Suite**:
   - Automated evaluation suite (`eval_ragas.py`) measuring **Faithfulness**, **Answer Relevancy**, **Context Precision**, and **Context Recall**.

---

## 📁 Project Structure

```
PDF Q&A/
├── config.py                 # Core configurations (chunk sizes, models, paths, LLM selector)
├── ingestion.py              # PyPDFLoader + 1000/200 chunking + metadata tagging
├── vectorstore.py            # ChromaDB cosine vectorstore + MiniLM embeddings + top 5 retriever
├── agent.py                  # LangGraph agent loop with InMemorySaver & RetrieverTool
├── chat.py                   # Interactive CLI chat supporting multiple PDF uploads & memory
├── app.py                    # Lightweight Gradio web UI (upload multiple PDFs & chat)
├── eval_ragas.py             # RAGAS evaluation test suite
├── generate_sample_pdfs.py   # Generates sample resumes (John Doe & Jane Smith)
├── requirements.txt          # Python dependencies
├── .env.example              # Example environment variables
└── README.md                 # Project documentation
```

---

## 🚀 Quickstart

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure Environment (Optional LLM Key)
Copy `.env.example` to `.env` and provide your API key for Google Gemini, Groq, or OpenAI:
```env
# Google Gemini (Default)
GOOGLE_API_KEY=your_gemini_api_key_here
GOOGLE_MODEL=gemini-1.5-flash

# Or Groq
# GROQ_API_KEY=your_groq_api_key_here
# GROQ_MODEL=llama-3.3-70b-versatile

# Or OpenAI
# OPENAI_API_KEY=your_openai_api_key_here
# OPENAI_MODEL=gpt-4o-mini
```
*(If no API key is provided, the system runs with local MiniLM embeddings and an offline fallback mode for local testing).*

---

### 3. Generate Sample Data (Resumes)
```bash
python generate_sample_pdfs.py
```
This generates two test resumes in `sample_data/`:
- `resume_john_doe.pdf` (Senior Backend & Distributed Systems Engineer)
- `resume_jane_smith.pdf` (Lead Machine Learning & NLP Engineer)

---

### 4. Run CLI Chat
```bash
python chat.py
```
Commands inside the CLI:
- `/upload <file1.pdf> <file2.pdf>`: Ingest custom PDF files.
- `/sample`: Ingest sample resumes.
- `/new`: Reset conversation memory and start a new session.
- `/exit`: Quit.

---

### 5. Run Web UI (Gradio)
```bash
python app.py
```
Open [http://127.0.0.1:7860](http://127.0.0.1:7860) in your browser:
- Drag and drop single or multiple PDFs.
- Click **Ingest Uploaded PDFs** or **Load Sample Resumes**.
- Ask multi-document or single-document questions interactively.

---

### 6. Run RAGAS Evaluation
```bash
python eval_ragas.py
```
The test suite:
1. Ingests sample resumes into ChromaDB.
2. Runs test cases (single-candidate details, comparative questions, and educational backgrounds).
3. Retrieves top 5 chunks via cosine similarity.
4. Computes Ragas metrics:
   - **Faithfulness**: Validates whether the answer is grounded in retrieved chunks.
   - **Answer Relevancy**: Assesses how well the answer addresses the question.
   - **Context Precision**: Evaluates whether relevant chunks appear at the top.
   - **Context Recall**: Verifies if all necessary ground truth information was retrieved.
