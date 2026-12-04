import time
from typing import Annotated, List, Optional, TypedDict
from langchain_core.tools import tool, create_retriever_tool
from langchain_core.messages import BaseMessage, SystemMessage, AIMessage, ToolMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import MemorySaver

from config import get_llm, TOP_K, DEFAULT_THREAD_ID, DEFAULT_RECURSION_LIMIT
from vectorstore import (
    get_retriever,
    get_indexed_candidates,
    get_indexed_documents_summary
)
from logger import logger


SYSTEM_PROMPT = """You are an accurate, helpful AI assistant specialized in analyzing uploaded PDF documents and resumes.

Current Loaded Context:
- Active Candidates in Database: {candidates}

Core Guidelines:
1. TOOL SELECTION:
   - Use `list_candidates` when asked who the candidates are or what profiles exist.
   - Use `list_documents` when asked which files have been uploaded or their chunk counts.
   - Use `pdf_retriever` to search for specific skills, experiences, education, or details from the documents.
2. COMPARATIVE & MULTI-CANDIDATE QUERIES:
   - When asked to compare or contrast multiple candidates or "all candidates":
     Issue targeted sub-queries for EACH candidate being compared (e.g. `pdf_retriever(query='<Candidate A> technical skills')` and `pdf_retriever(query='<Candidate B> technical skills')`).
     You have a tool-calling loop and can call tools in parallel or sequentially.
3. FACTUAL CITATION:
   - Explicitly cite the Candidate Name, Document Name, and Section/Page for each fact you present.
   - If information is missing from the retrieved context, state clearly that it is not documented in the provided files.
4. JOB SCREENING & EVALUATION (EXHAUSTIVE REQUIREMENT):
   - When given a Job Description (JD), job opening, or set of role requirements:
     You MUST systematically evaluate EVERY candidate listed in 'Active Candidates in Database'.
     NEVER skip, prune, or assume a candidate is not suited based merely on their title, degree, or prior conversational turns.
     You MUST invoke `pdf_retriever` for EACH candidate against the key required skills (e.g. `pdf_retriever(query='<Candidate> <primary skills>')`) before rendering your final fit analysis.
"""


class AgentState(TypedDict):
    """
    Structured state schema preventing context bloat.
    - messages: conversational message history (uses add_messages reducer)
    - retrieved_docs: latest retrieved chunk text (last-write-wins)
    - loop_step: counter preventing runaway executions
    """
    messages: Annotated[List[BaseMessage], add_messages]
    retrieved_docs: List[str]
    loop_step: int


@tool
def list_candidates() -> str:
    """
    Lists all candidate names currently stored in the vector database.
    Use this tool whenever asked who the candidates are, or to discover candidate names before comparing them.
    """
    logger.info("[Tool Call] list_candidates invoked")
    candidates = get_indexed_candidates()
    if not candidates:
        return "No candidates are currently indexed in the database. Please upload or ingest resumes first."
    return "Indexed Candidates in Database:\n" + "\n".join(f"- {c}" for c in candidates)


@tool
def list_documents() -> str:
    """
    Lists all PDF files and their indexed chunk counts currently stored in the vector database.
    Use this tool when asked what documents are available or loaded.
    """
    logger.info("[Tool Call] list_documents invoked")
    docs = get_indexed_documents_summary()
    if not docs:
        return "No documents are currently indexed in the database."
    return "Indexed PDF Documents:\n" + "\n".join(
        f"- {d['file_name']} (Candidate: {d['candidate_name']}, Chunks: {d['chunks']})"
        for d in docs
    )


def create_rag_graph(retriever=None, llm=None, checkpointer=None):
    """
    Builds and compiles the LangGraph RAG agent with:
    - Custom AgentState schema (isolated messages, retrieved_docs, loop_step)
    - MemorySaver checkpointer
    - MMR-based retriever tool + candidate/document inspection tools
    - Dynamic tool loop with recursion limit and real-time logging
    """
    if retriever is None:
        retriever = get_retriever(top_k=TOP_K, search_type="mmr")

    if llm is None:
        llm = get_llm()

    if checkpointer is None:
        checkpointer = MemorySaver()

    # Create retriever tool with MMR
    retriever_tool = create_retriever_tool(
        retriever,
        name="pdf_retriever",
        description=(
            f"Retrieves top {TOP_K} diverse chunks from uploaded PDFs/resumes using MMR. "
            "For comparative questions across multiple candidates, call this tool with targeted queries "
            "for EACH specific candidate or section (e.g. 'Jane Smith technical skills', 'John Doe experience')."
        )
    )

    tools = [retriever_tool, list_candidates, list_documents]
    llm_with_tools = llm.bind_tools(tools)

    def agent_node(state: AgentState):
        messages = state.get("messages", [])
        loop_step = state.get("loop_step", 0) + 1

        active_candidates = get_indexed_candidates()
        cand_str = ", ".join(active_candidates) if active_candidates else "None uploaded yet"
        formatted_prompt = SYSTEM_PROMPT.format(candidates=cand_str)

        call_messages = [SystemMessage(content=formatted_prompt)] + list(messages)

        logger.info(f"[Agent Loop] Step {loop_step}: Invoking LLM...")
        t0 = time.time()
        try:
            response = llm_with_tools.invoke(call_messages)
            duration = time.time() - t0
            tool_calls = getattr(response, "tool_calls", [])
            if tool_calls:
                t_names = [tc.get("name") for tc in tool_calls]
                logger.info(f"[Agent Loop] Step {loop_step}: LLM issued {len(tool_calls)} tool call(s): {t_names} in {duration:.2f}s")
            else:
                logger.info(f"[Agent Loop] Step {loop_step}: LLM produced final response in {duration:.2f}s")
        except Exception as e:
            duration = time.time() - t0
            logger.error(f"[Agent Loop] Step {loop_step}: LLM invocation failed after {duration:.2f}s: {e}")
            raise e

        return {
            "messages": [response],
            "loop_step": loop_step
        }

    def tool_capture_node(state: AgentState):
        """
        Executes tools via ToolNode and logs each execution and its latency.
        """
        last_msg = state["messages"][-1] if state.get("messages") else None
        if hasattr(last_msg, "tool_calls") and last_msg.tool_calls:
            for tc in last_msg.tool_calls:
                logger.info(f"[Tools Node] Executing '{tc.get('name')}' with query/args: {tc.get('args')}")

        t0 = time.time()
        tool_node = ToolNode(tools)
        result = tool_node.invoke(state)
        duration = time.time() - t0

        logger.info(f"[Tools Node] Finished tool execution in {duration:.2f}s")

        latest_tool_messages = [
            m.content for m in result.get("messages", [])
            if isinstance(m, ToolMessage) and m.name == "pdf_retriever"
        ]
        return {
            "messages": result["messages"],
            "retrieved_docs": latest_tool_messages
        }

    # Build StateGraph with custom AgentState
    workflow = StateGraph(AgentState)

    workflow.add_node("agent", agent_node)
    workflow.add_node("tools", tool_capture_node)

    workflow.add_edge(START, "agent")
    workflow.add_conditional_edges("agent", tools_condition)
    workflow.add_edge("tools", "agent")

    app = workflow.compile(checkpointer=checkpointer)
    return app


class RAGChatSystem:
    """
    Wrapper for interacting with the LangGraph RAG agent.
    Maintains session history via thread_id and sets recursion limit.
    """
    def __init__(self, thread_id: str = DEFAULT_THREAD_ID):
        self.thread_id = thread_id
        self.config = {
            "configurable": {"thread_id": self.thread_id},
            "recursion_limit": DEFAULT_RECURSION_LIMIT
        }
        self.graph = create_rag_graph()

    def chat(self, user_query: str) -> str:
        """
        Sends user message to LangGraph and returns the final AI assistant response.
        """
        logger.info(f"[Chat System] Received query: '{user_query}' [session: {self.thread_id[:8]}]")
        t0 = time.time()
        try:
            events = self.graph.invoke(
                {"messages": [("user", user_query)]},
                config=self.config
            )
            duration = time.time() - t0
            logger.info(f"[Chat System] Query completed in {duration:.2f}s")
            return events["messages"][-1].content
        except Exception as e:
            duration = time.time() - t0
            logger.error(f"[Chat System] Query failed after {duration:.2f}s: {e}")
            raise e
