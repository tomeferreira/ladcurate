"""
agent.py - Report Agent
"""

import streamlit as st
from pathlib import Path
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage
from langchain.agents.middleware import wrap_tool_call
from langchain.agents import create_agent
from langgraph.errors import GraphRecursionError

from src.curatedata.loggers.loggers import RunLogger, AgentLoggerCallback
import src.curatedata.llm.report_agent.tools as t
from src.curatedata.utils.helpers import load_config

load_dotenv()
config = load_config()

# ── Configuration ─────────────────────────────────────────────────────────────

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_MODEL = config["llm_agents"]["report"]

# ── Tool Call helpers ─────────────────────────────────────────────────────

@wrap_tool_call
def handle_tool_errors(request, handler):
    """Handle tool execution errors with custom messages."""
    try:
        return handler(request)
    except Exception as e:
        return ToolMessage(
            content=f"Tool error: Please check your input and try again. ({str(e)})",
            tool_call_id=request.tool_call["id"]
        )

# ── Agent factory ─────────────────────────────────────────────────────────────

def build_agent(api_key: str, model: str, system_prompt: str, callbacks: list = None):
    llm = ChatOpenAI(
        model=model,
        openai_api_key=api_key,
        openai_api_base=OPENROUTER_BASE_URL,
        temperature=0,
    )

    agent = create_agent(
        model=llm,
        tools=t.ALL_TOOLS,
        middleware=[handle_tool_errors],
        system_prompt=SystemMessage(content=system_prompt),
    )
    # Wrap invoke to always attach callbacks
    callbacks_to_save = callbacks or []
    original_invoke = agent.invoke
    def invoke_with_callbacks(input_to_save, config=None, **kwargs):
        config = config or {}
        config.setdefault("callbacks", []).extend(callbacks_to_save)
        return original_invoke(input_to_save, config=config, **kwargs)
    agent.invoke = invoke_with_callbacks
    return agent


# ── Session runner ────────────────────────────────────────────────────────────

def run_session(agent) -> str:
    messages = [HumanMessage(content="Generate a report")]
    n_try = 0

    while True:
        try:
            agent.invoke(
                {"messages": messages},
                config={"recursion_limit": 100}
            )
            break
        except GraphRecursionError:
            return "(agent hit tool call limit)"
        except Exception:
            n_try += 1
            if n_try > 5:
                raise
            continue

    report = ""
    for section in t.doc_sections:
        report += f"<h1 style='margin-top: 20px;'> {section} </h1>\n\n"
        report += t.doc_sections[section] + "\n\n"

    return report

def make_agent(
        central_node,
        pattern_report: str | None,
        environment_structure: str | None,
        logger: RunLogger,
        verbose: bool = True
    ):

    t.init_tools(
        central_node=central_node,
        pattern_report=pattern_report,
        environment_structure=environment_structure
    )

    callback = AgentLoggerCallback(
            logger=logger,
            agent="report",
            verbose=verbose
        )

    system_prompt = Path(config["paths"]["prompts"]["report_role"]).read_text(encoding="utf-8")

    agent = build_agent(
        api_key=st.secrets["OPEN_ROUTER_KEY"],
        model=DEFAULT_MODEL,
        system_prompt=system_prompt,
        callbacks=[callback]
    )
    return agent

