import os
import requests
from bs4 import BeautifulSoup
from typing import Annotated, TypedDict

#from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage, AnyMessage
from langchain_core.tools import tool
from langchain_community.tools import DuckDuckGoSearchRun, WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper, DuckDuckGoSearchAPIWrapper
from langchain_experimental.tools import PythonREPLTool

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition


from dotenv import load_dotenv

load_dotenv()

# 1. Tools definition

ddg_wrapper = DuckDuckGoSearchAPIWrapper(backend="html", max_results=5)
ddg_runner = DuckDuckGoSearchRun(api_wrapper=ddg_wrapper)
wiki_runner = WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper(top_k_results=3, doc_content_chars_max=3500))
python_repl= PythonREPLTool()

@tool
def search_tool(query: str) -> str:
    """Searches the web using DuckDuckGo for facts, articles, and general information."""
    try:
        return ddg_runner.invoke(query)
    except Exception as e:
        return f"Web search failed: {e}. Try using `wiki_tool` or `visit_webpage` instead."

@tool
def wiki_tool(query: str) -> str:
    """Searches Wikipedia for encyclopedic articles, discographies, history, and Featured Articles."""
    try:
        return wiki_runner.invoke(query)
    except Exception as e:
        return f"Wikipedia search failed: {e}"

@tool
def visit_webpage(url: str) -> str:
    """Visits a webpage URL and extracts its readable text content."""
    try:
        headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
        res = requests.get(url, headers=headers, timeout=10)
        res.raise_for_status()
        soup = BeautifulSoup(res.text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer"]):
            tag.decompose()
        text = " ".join(soup.stripped_strings)
        return text[:12000] 
    except Exception as e:
        return f"Error visiting webpage: {e}"

tools = [search_tool, wiki_tool, visit_webpage, python_repl]

# 2. Graph definition (STATE)

class AgentState(TypedDict):
    # 'add_messages' accumulates the message history and tool responses
    messages: Annotated[list[AnyMessage], add_messages]

# 3. Main agent class
class BasicAgent:
    def __init__(self):
        # Groq initialization and tool binding
        llm = ChatGoogleGenerativeAI(
            model="gemini-2.8-flash",
            google_api_key=os.getenv("GEMINI_API_KEY"),
            temperature=0.0
        )
        self.llm_with_tools = llm.bind_tools(tools)
        
        # Strict system prompt to meet the exact GAIA format
        self.system_prompt = SystemMessage(
            content=(
                "You are an expert AI assistant solving the GAIA benchmark.\n\n"
                "STRICT TOOL ALLOWLIST:\n"
                "You have access to ONLY four tools with these exact names:\n"
                "- `search_tool`\n"
                "- `wiki_tool`\n"
                "- `visit_webpage`\n"
                "- `Python_REPL`\n"
                "NEVER call any other tool name (such as `find_in_page`, `python`, `calculator`, or `browser`). "
                "If a webpage is long, inspect its text directly or write Python code in `Python_REPL` to search/filter text.\n\n"
                "MANDATORY EXECUTION RULES:\n"
                "1. NEVER do math, arithmetic, counting, string reversal, sorting, or date calculations "
                "in your head. ALWAYS invoke `Python_REPL` and use `print(...)` to verify the exact result.\n"
                "2. For Wikipedia questions (discographies, historical facts, Featured Articles), "
                "prefer `wiki_tool` or `visit_webpage` on `https://en.wikipedia.org/wiki/...`.\n"
                "3. When `[ATTACHED FILE PATH]` is present in the prompt, ALWAYS use `Python_REPL` "
                "(with `pandas`, `openpyxl`, `csv`, or `open()`) to read and analyze the local file.\n\n"
                "CRITICAL FINAL OUTPUT FORMAT:\n"
                "- Output ONLY the raw final answer (a single number, a name, a date, a short phrase, or a comma-separated list).\n"
                "- Do NOT include `<think>` tags, reasoning steps, explanations, full sentences, markdown formatting, "
                "trailing periods, or introductory text like 'The answer is'."
            )
        )

        # Build and compile the graph
        self.graph = self._build_graph()

    def _assistant_node(self, state: AgentState) -> dict:
        # Inject SystemMessage to the beginning with the accumulated messages within the STATE
        messages = [self.system_prompt] + state["messages"]
        response = self.llm_with_tools.invoke(messages)
        return {"messages": [response]}

    def _build_graph(self):
        builder = StateGraph(AgentState)

        # Register nodes
        builder.add_node("assistant", self._assistant_node)
        builder.add_node("tools", ToolNode(tools))

        # Define edges
        builder.add_edge(START, "assistant")
        builder.add_conditional_edges(
            "assistant",
            tools_condition, # If the LLM asks for a tool it goes to "tools", otherwise it goes to END
        )

        builder.add_edge("tools", "assistant") # After it executes the tool, it comes back to the LLM (it is a loop)

        return builder.compile()

    def __call__(self, question: str) -> str:
        try:
            # Execute the graph with recursion_limit to avoid infinite loops
            final_state = self.graph.invoke(
                {"messages": [HumanMessage(content=question)]},
                config={"recursion_limit": 15}
            )

            # Get the last generated message text by the assistant
            last_message = final_state["messages"][-1].content
            if isinstance(last_message, list):
                text_parts = [block.get("text", "") for block in last_message if isinstance(block, dict)]
                return "".join(text_parts).strip()
            return str(last_message).strip()

        except Exception as e:
            print(f"Error executing the graph in LangGraph: {e}")
            return "Error"


