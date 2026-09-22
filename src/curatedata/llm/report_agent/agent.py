"""
Module containing the code for the Report Agent
"""

import streamlit as st
from pathlib import Path
from dotenv import load_dotenv
from typeguard import typechecked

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

@typechecked
def build_agent(api_key: str, model: str, system_prompt: str, callbacks: list = None):
    """
    Builds a report agent with the specified configuration.

    Args:
        api_key (str): The API key for OpenAI.
        model (str): The model name to use for the agent.
        system_prompt (str): The system prompt to initialize the agent.
        callbacks (list, optional): A list of callback functions to attach to the agent.
    Returns:
        An instance of the report agent.
    """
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
    """
    Given an agent, runs a session to generate a report.

    Args:
        agent: The report agent to run the session with.
    Returns:
        str: The generated report as a string.
    """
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
    """
    Initilizes the tools, logging and builds the report agent.

    Args:
        central_node: The central node for the agent's operations.
        pattern_report (str | None): The pattern report to be used by the agent.
        environment_structure (str | None): The environment structure for the agent.
        logger (RunLogger): The logger instance for logging agent activities.
        verbose (bool, optional): Whether to enable verbose logging. Defaults to True.
    Returns:
        An instance of the report agent.
    """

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

