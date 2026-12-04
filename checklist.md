# RAG LangGraph Project — Implementation Status & Architecture Checklist

> Status: Updated with completed Critical and High priority implementations.

---

## 🔍 Architecture Summary

The project now operates on an **Agentic Multi-Document RAG** architecture with:
1. **Section-Aware Document Parsing:** Using PyMuPDF to extract logical resume sections (`Technical Skills`, `Work Experience`, `Education`, `Professional Summary`).
2. **Chunk Deduplication via Upsert:** Deterministic MD5 hash IDs derived from `f"{file_name}:{section}:{chunk_index}:{content_hash}"` to prevent duplicate bloat upon re-ingestion.
3. **Safe Chunk Bounds for MiniLM:** Chunks bounded to 750 characters (~150-180 tokens), safely within MiniLM's 256-token limit.
4. **MMR Vector Retrieval:** Chroma DB configured with Maximal Marginal Relevance (`fetch_k=20, k=5, lambda_mult=0.5`) to eliminate candidate clumping without 1.1GB cross-encoder overhead.
5. **Dynamic Metadata Inspection Tools:** Built-in `list_candidates` and `list_documents` tools querying Chroma metadata.
6. **LangGraph Custom State & Hardened Loop:** Custom `AgentState` schema isolating chat history from retrieved docs, single clean system prompt injection, dynamic candidate query decomposition, and `recursion_limit=15`.

---

## ☑️ IMPLEMENTATION STATUS CHECKLIST

### 1. 🧠 LLM Harness & LangGraph Agent

| Item | Description | Status |
| :--- | :--- | :--- |
| **Custom State Schema** | `AgentState` TypedDict separating `messages`, `retrieved_docs`, and `loop_step` to prevent context bloat | ✅ **Implemented** |
| **Loop Recursion Limit** | Configured `recursion_limit=15` across graph execution to prevent runaway loops | ✅ **Implemented** |
| **System Prompt Injection** | System prompt formatted with active candidate names and passed cleanly to call messages without re-prepends | ✅ **Implemented** |
| **Dynamic Query Decomposition** | In offline mock and prompt: dynamically detects candidates from metadata instead of hardcoded strings | ✅ **Implemented** |

### 2. 🛠️ Agent Tools

| Item | Description | Status |
| :--- | :--- | :--- |
| **`list_candidates` Tool** | Queries Chroma metadata and returns all unique candidate names | ✅ **Implemented** |
| **`list_documents` Tool** | Queries Chroma metadata and returns all source files, candidate attribution, and chunk counts | ✅ **Implemented** |
| **`pdf_retriever` Tool** | Enhanced description instructing targeted per-candidate queries with MMR diversity | ✅ **Implemented** |
| **Web Search Tool** | Optional hybrid external search | ⏹️ **Deprioritized** (PDF-focused) |

### 3. 📄 PDF Parsing & Chunking

| Item | Description | Status |
| :--- | :--- | :--- |
| **Section-Aware Parsing** | Parses resume sections (`Technical Skills`, `Work Experience`, `Education`, etc.) via PyMuPDF | ✅ **Implemented** |
| **Safe MiniLM Chunk Sizing** | Chunk size set to 750 with 150 overlap (~150-180 tokens), staying within 256 token limit | ✅ **Implemented** |
| **Enriched Chunk Headers** | Prepend `[Source: ... \| Candidate: ... \| Section: ... \| Page: ...]` to ensure complete entity attribution | ✅ **Implemented** |
| **OCR for Scanned PDFs** | OCR integration | ⏹️ **Excluded** (digital PDFs) |

### 4. 🧮 Embeddings & Vector Store

| Item | Description | Status |
| :--- | :--- | :--- |
| **Chunk Deduplication (Upsert)** | Deterministic MD5 IDs preventing duplicates on repeated ingestion | ✅ **Implemented** |
| **MMR Diversity Retrieval** | `search_type="mmr"`, `k=5`, `fetch_k=20`, `lambda_mult=0.5` | ✅ **Implemented** |
| **Candidate Deletion Utility** | `delete_candidate(name)` to remove all chunks belonging to a specific candidate | ✅ **Implemented** |
| **Metadata Discovery Functions** | `get_indexed_candidates()` and `get_indexed_documents_summary()` | ✅ **Implemented** |
| **Model Selection** | `all-MiniLM-L6-v2` with singleton caching | ✅ **Retained & Optimized** |
| **Hybrid BM25 Search** | Sparse + dense dual indexing | ⏹️ **Deprioritized** |

### 5. 🖥️ UI & Evaluation

| Item | Description | Status |
| :--- | :--- | :--- |
| **Index Status Display** | Gradio sidebar displays real-time candidate list, document names, and chunk counts | ✅ **Implemented** |
| **Candidate Deletion in UI** | Text input and button to delete a candidate's data from Chroma DB | ✅ **Implemented** |
| **RAGAS Test Suite** | Evaluates pipeline with top-5 MMR retrieval, section-aware chunks, and candidate metadata | ✅ **Verified** |
