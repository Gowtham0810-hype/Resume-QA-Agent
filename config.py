import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# Base paths
BASE_DIR = Path(__file__).resolve().parent
CHROMA_PERSIST_DIR = str(BASE_DIR / "chroma_db")
UPLOAD_DIR = str(BASE_DIR / "uploads")

# Chunking settings
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# Embedding settings
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
COLLECTION_NAME = "pdf_rag_collection"
TOP_K = 5  # Top 5 chunks based on cosine similarity

# LangGraph Memory Settings
DEFAULT_THREAD_ID = "rag_chat_session"


def get_llm():
    """
    Returns an initialized LLM based on available API keys.
    Supports Google Gemini, Groq, or OpenAI.
    Falls back to a deterministic tool-calling mock for local offline testing.
    """
    google_api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    groq_api_key = os.getenv("GROQ_API_KEY")
    openai_api_key = os.getenv("OPENAI_API_KEY")

    if google_api_key:
        from langchain_google_genai import ChatGoogleGenerativeAI
        model_name = os.getenv("GOOGLE_MODEL", "gemini-1.5-flash")
        return ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=google_api_key,
            temperature=0.0
        )
    elif groq_api_key:
        from langchain_groq import ChatGroq
        model_name = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
        return ChatGroq(
            model=model_name,
            groq_api_key=groq_api_key,
            temperature=0.0
        )
    elif openai_api_key:
        from langchain_openai import ChatOpenAI
        model_name = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        return ChatOpenAI(
            model=model_name,
            api_key=openai_api_key,
            temperature=0.0
        )
    else:
        # Fallback tool-calling chat model for offline testing when no external key is configured
        from langchain_core.language_models.chat_models import BaseChatModel
        from langchain_core.messages import AIMessage, ToolMessage, BaseMessage
        from langchain_core.outputs import ChatResult, ChatGeneration
        from typing import List, Optional
        import uuid

        class OfflineMockChatModel(BaseChatModel):
            tools: list = []

            @property
            def _llm_type(self) -> str:
                return "offline_mock"

            def _generate(
                self,
                messages: List[BaseMessage],
                stop: Optional[List[str]] = None,
                run_manager=None,
                **kwargs
            ) -> ChatResult:
                last_msg = messages[-1]

                # If previous steps returned tool executions, synthesize from all retrieved tool messages
                tool_messages = [m for m in messages if isinstance(m, ToolMessage)]
                if tool_messages:
                    summaries = []
                    for idx, tm in enumerate(tool_messages, 1):
                        summaries.append(f"[Retrieved Chunks for Sub-Query {idx}]:\n{tm.content[:280]}...")
                    content = (
                        "Synthesized multi-query response from retrieved candidate chunks:\n\n"
                        + "\n\n".join(summaries)
                        + "\n\n(Note: Set GOOGLE_API_KEY, GROQ_API_KEY, or OPENAI_API_KEY in .env to use live LLMs.)"
                    )
                    ai_msg = AIMessage(content=content)
                    return ChatResult(generations=[ChatGeneration(message=ai_msg)])

                # First step: check if query asks to compare or asks about multiple candidates (Fix B: Query Decomposition)
                user_query_lower = str(last_msg.content).lower()
                if "compare" in user_query_lower or "all candidates" in user_query_lower or ("john" in user_query_lower and "jane" in user_query_lower):
                    # Decompose into parallel targeted candidate queries
                    tool_calls = [
                        {
                            "name": "pdf_retriever",
                            "args": {"query": "John Doe technical skills and experience"},
                            "id": f"call_{uuid.uuid4().hex[:8]}",
                            "type": "tool_call"
                        },
                        {
                            "name": "pdf_retriever",
                            "args": {"query": "Jane Smith technical skills and experience"},
                            "id": f"call_{uuid.uuid4().hex[:8]}",
                            "type": "tool_call"
                        }
                    ]
                else:
                    tool_calls = [
                        {
                            "name": "pdf_retriever",
                            "args": {"query": str(last_msg.content)},
                            "id": f"call_{uuid.uuid4().hex[:8]}",
                            "type": "tool_call"
                        }
                    ]

                ai_msg = AIMessage(content="", tool_calls=tool_calls)
                return ChatResult(generations=[ChatGeneration(message=ai_msg)])

            def bind_tools(self, tools, **kwargs):
                self.tools = tools
                return self

        return OfflineMockChatModel()
