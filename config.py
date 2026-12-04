import os
from pathlib import Path
from dotenv import load_dotenv
from logger import logger

load_dotenv()

# Base paths
BASE_DIR = Path(__file__).resolve().parent
CHROMA_PERSIST_DIR = str(BASE_DIR / "chroma_db")
UPLOAD_DIR = str(BASE_DIR / "uploads")

# Chunking settings
CHUNK_SIZE = 750
CHUNK_OVERLAP = 150

# Embedding settings (using CPU-friendly local MiniLM)
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
COLLECTION_NAME = "pdf_rag_collection"
TOP_K = 5  # Top 5 chunks based on MMR diversity & cosine similarity

# LangGraph Execution Settings
DEFAULT_THREAD_ID = "rag_chat_session"
DEFAULT_RECURSION_LIMIT = 15


def get_llm():
    """
    Returns an initialized LLM based on user preference or available API keys.
    Supports Groq, Google Gemini, or OpenAI with strict timeouts to prevent hangs.
    Falls back to a dynamic tool-calling mock for local offline testing.
    """
    provider_pref = os.getenv("LLM_PROVIDER", "").strip().lower()
    google_api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    groq_api_key = os.getenv("GROQ_API_KEY")
    openai_api_key = os.getenv("OPENAI_API_KEY")

    # 1. Explicit Groq preference, or Groq available
    if (provider_pref == "groq" or (not provider_pref and groq_api_key)) and groq_api_key:
        try:
            from langchain_groq import ChatGroq
            model_name = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
            logger.info(f"[LLM Init] Using Groq with model: '{model_name}' (timeout=25s, max_retries=2)")
            return ChatGroq(
                model=model_name,
                groq_api_key=groq_api_key,
                temperature=0.0,
                max_retries=2,
                timeout=25.0
            )
        except Exception as e:
            logger.error(f"[LLM Init] Failed to initialize Groq: {e}")

    # 2. Google Gemini
    if (provider_pref == "gemini" or (not provider_pref and google_api_key)) and google_api_key:
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
            model_name = os.getenv("GOOGLE_MODEL", "gemini-3.8-flash")
            logger.info(f"[LLM Init] Using Google Gemini with model: '{model_name}' (timeout=25s, max_retries=2)")
            return ChatGoogleGenerativeAI(
                model=model_name,
                google_api_key=google_api_key,
                temperature=0.0,
                max_retries=2,
                timeout=25.0
            )
        except Exception as e:
            logger.error(f"[LLM Init] Failed to initialize Google Gemini: {e}")

    # 3. OpenAI
    if (provider_pref == "openai" or openai_api_key) and openai_api_key:
        try:
            from langchain_openai import ChatOpenAI
            model_name = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
            logger.info(f"[LLM Init] Using OpenAI with model: '{model_name}'")
            return ChatOpenAI(
                model=model_name,
                api_key=openai_api_key,
                temperature=0.0,
                max_retries=2,
                timeout=25.0
            )
        except Exception as e:
            logger.error(f"[LLM Init] Failed to initialize OpenAI: {e}")

    # Fallback tool-calling chat model for offline testing without hardcoded candidate names
    logger.warning("[LLM Init] No live API key active or provider initialization failed. Falling back to DynamicOfflineMockChatModel.")
    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.messages import AIMessage, ToolMessage, BaseMessage
    from langchain_core.outputs import ChatResult, ChatGeneration
    from typing import List, Optional
    import uuid

    class DynamicOfflineMockChatModel(BaseChatModel):
        tools: list = []

        @property
        def _llm_type(self) -> str:
            return "dynamic_offline_mock"

        def _generate(
            self,
            messages: List[BaseMessage],
            stop: Optional[List[str]] = None,
            run_manager=None,
            **kwargs
        ) -> ChatResult:
            last_msg = messages[-1]

            tool_messages = [m for m in messages if isinstance(m, ToolMessage)]
            if tool_messages:
                summaries = []
                for idx, tm in enumerate(tool_messages, 1):
                    summaries.append(f"[Retrieved Context from Tool Call {idx}]:\n{tm.content[:320]}...")
                content = (
                    "Synthesized multi-query response from retrieved candidate chunks:\n\n"
                    + "\n\n".join(summaries)
                    + "\n\n(Note: Live Groq or Gemini provider can be selected in .env via LLM_PROVIDER=groq or LLM_PROVIDER=gemini.)"
                )
                ai_msg = AIMessage(content=content)
                return ChatResult(generations=[ChatGeneration(message=ai_msg)])

            user_query_lower = str(last_msg.content).lower()

            from vectorstore import get_indexed_candidates
            indexed_candidates = get_indexed_candidates()

            if any(k in user_query_lower for k in ["who are the candidates", "list candidates", "what candidates", "all candidates are in"]):
                call_id = f"call_{uuid.uuid4().hex[:8]}"
                tool_call = {
                    "name": "list_candidates",
                    "args": {},
                    "id": call_id,
                    "type": "tool_call"
                }
                return ChatResult(generations=[ChatGeneration(message=AIMessage(content="", tool_calls=[tool_call]))])

            is_comparison = any(k in user_query_lower for k in ["compare", "contrast", "all candidates", "versus", "vs"])

            if is_comparison and indexed_candidates:
                tool_calls = []
                for cand in indexed_candidates:
                    tool_calls.append({
                        "name": "pdf_retriever",
                        "args": {"query": f"{cand} technical skills and experience"},
                        "id": f"call_{uuid.uuid4().hex[:8]}",
                        "type": "tool_call"
                    })
                return ChatResult(generations=[ChatGeneration(message=AIMessage(content="", tool_calls=tool_calls))])

            call_id = f"call_{uuid.uuid4().hex[:8]}"
            tool_call = {
                "name": "pdf_retriever",
                "args": {"query": str(last_msg.content)},
                "id": call_id,
                "type": "tool_call"
            }
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content="", tool_calls=[tool_call]))])

        def bind_tools(self, tools, **kwargs):
            self.tools = tools
            return self

    return DynamicOfflineMockChatModel()
