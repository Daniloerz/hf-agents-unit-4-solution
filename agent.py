import os
import requests
from bs4 import BeautifulSoup
from typing import Annotated, TypedDict

from langchain_groq import ChatGroq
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
        return text[:6000] 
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
        llm = ChatGroq(
            model="openai/gpt-oss-120b",
            api_key=os.getenv("GROQ_API_KEY"),
            temperature=0.0
        )
        self.llm_with_tools = llm.bind_tools(tools)
        
        # Strict system prompt to meet the exact GAIA format
        self.system_prompt = SystemMessage(
            content=(
                "You are an expert AI assistant solving the GAIA benchmark. "
                "Use your tools (`search_tool`, `wiki_tool`, `visit_webpage`, and `Python_REPL`) "
                "to verify facts and compute exact answers.\n"
                "MANDATORY TOOL RULES:\n"
                "1. NEVER do math, arithmetic, counting, string reversal, or date calculations "
                "in your head. You MUST ALWAYS invoke the `Python_REPL` tool to execute Python code "
                "for any calculation, and use `print(...)` to inspect the result before answering.\n"
                "2. For Wikipedia questions (discographies, historical facts, Featured Articles), "
                "prefer `wiki_tool` or `visit_webpage` on `https://en.wikipedia.org/wiki/...`.\n"
                "3. If `[ATTACHED FILE PATH]` is provided in the prompt, use `Python_REPL` "
                "(e.g., `pandas`, `openpyxl`, or `open()`) to read and inspect the file.\n"
                "CRITICAL OUTPUT RULE: Your final response MUST contain ONLY the exact answer "
                "(a single number, a name, a date, a short phrase, or a comma-separated list). "
                "Do NOT write full sentences, explanations, markdown formatting, or phrases "
                "like 'The answer is'. Just output the raw answer."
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
            return str(last_message).strip()

        except Exception as e:
            print(f"Error executing the graph in LangGraph: {e}")
            return "Error"


