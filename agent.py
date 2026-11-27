from typing import Optional
from langchain_core.tools import create_retriever_tool
from langchain_core.messages import SystemMessage
from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import MemorySaver

from config import get_llm, TOP_K, DEFAULT_THREAD_ID
from vectorstore import get_retriever


SYSTEM_PROMPT = """You are an accurate, helpful AI assistant specialized in analyzing uploaded PDF documents and resumes.

Core Instructions:
1. Always use the 'pdf_retriever' tool to retrieve relevant chunks before answering factual questions about the documents.
2. The retrieved chunks contain metadata including Candidate Name, Document/File Name, and Page numbers.
3. MULTI-CANDIDATE & COMPARATIVE QUERY DECOMPOSITION (CRITICAL):
   - When asked to compare, contrast, or evaluate multiple candidates or "all candidates" (e.g., "Compare the skills of all candidates" or "Compare John Doe and Jane Smith"):
     NEVER rely on a single broad query like "Compare the skills of all candidates", as naive similarity will disproportionately retrieve chunks from only one resume.
     INSTEAD, DECOMPOSE THE QUERY:
     a. Issue distinct, targeted tool calls for EACH candidate being compared (e.g., call `pdf_retriever(query='John Doe technical skills')` AND call `pdf_retriever(query='Jane Smith technical skills')`).
     b. You can invoke `pdf_retriever` multiple times (in parallel in a single turn, or sequentially across loop turns) until you have retrieved chunks for each relevant candidate.
4. When answering questions comparing multiple candidates or resumes, explicitly cite candidate names and their respective details from their retrieved chunks.
5. Base your answers strictly on the retrieved document context. If the answer cannot be found, clearly say you don't know based on the provided documents.
"""


def create_rag_graph(retriever=None, llm=None, checkpointer=None):
    """
    Builds and compiles the LangGraph RAG agent with:
    - InMemorySaver (MemorySaver) checkpointer
    - RetrieverTool alone with loop (agent <-> tools loop via tools_condition)
    - Cosine similarity top 5 chunks
    """
    if retriever is None:
        retriever = get_retriever(top_k=TOP_K)

    if llm is None:
        llm = get_llm()

    if checkpointer is None:
        checkpointer = MemorySaver()

    # Create retriever tool alone
    retriever_tool = create_retriever_tool(
        retriever,
        name="pdf_retriever",
        description=(
            f"Retrieves top {TOP_K} chunks from uploaded PDFs and resumes using cosine similarity. "
            "IMPORTANT: For comparative questions or multiple candidates, call this tool with targeted queries "
            "for EACH specific candidate or document (e.g., 'John Doe skills', 'Jane Smith skills')."
        )
    )

    tools = [retriever_tool]
    llm_with_tools = llm.bind_tools(tools)

    def agent_node(state: MessagesState):
        messages = state["messages"]
        # Ensure system prompt is present at the start of conversation
        if not messages or not isinstance(messages[0], SystemMessage):
            full_messages = [SystemMessage(content=SYSTEM_PROMPT)] + messages
        else:
            full_messages = messages

        response = llm_with_tools.invoke(full_messages)
        return {"messages": [response]}

    # Build the StateGraph
    workflow = StateGraph(MessagesState)

    # Add agent node and tool node
    workflow.add_node("agent", agent_node)
    workflow.add_node("tools", ToolNode(tools))

    # Flow: START -> agent
    workflow.add_edge(START, "agent")

    # Conditional edge: agent -> tools OR END
    workflow.add_conditional_edges(
        "agent",
        tools_condition
    )

    # Loop edge: tools -> agent
    workflow.add_edge("tools", "agent")

    # Compile with InMemorySaver checkpointer
    app = workflow.compile(checkpointer=checkpointer)
    return app


class RAGChatSystem:
    """
    Clean wrapper for interacting with the LangGraph RAG agent.
    Maintains session history via thread_id.
    """
    def __init__(self, thread_id: str = DEFAULT_THREAD_ID):
        self.thread_id = thread_id
        self.config = {"configurable": {"thread_id": self.thread_id}}
        self.graph = create_rag_graph()

    def chat(self, user_query: str) -> str:
        """
        Sends user message to LangGraph and returns the final AI assistant response.
        """
        events = self.graph.invoke(
            {"messages": [("user", user_query)]},
            config=self.config
        )
        return events["messages"][-1].content
