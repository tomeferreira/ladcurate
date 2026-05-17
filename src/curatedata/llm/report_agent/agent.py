"""
agent.py — Report Agent
"""

import os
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
    _callbacks = callbacks or []
    original_invoke = agent.invoke
    def invoke_with_callbacks(input, config=None, **kwargs):
        config = config or {}
        config.setdefault("callbacks", []).extend(_callbacks)
        return original_invoke(input, config=config, **kwargs)
    agent.invoke = invoke_with_callbacks
    return agent


# ── Session runner ────────────────────────────────────────────────────────────

def run_session(agent, task: str) -> str:
    messages = [HumanMessage(content=task)]
    n_try = 0

    while True:
        try:
            result = agent.invoke(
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

    return result

def make_agent(
        logger: RunLogger,
        verbose: bool = True
    ):

    t.init_tools()

    callback = AgentLoggerCallback(
            logger=logger,
            agent="report",
            verbose=verbose
        )

    system_prompt = Path(config["paths"]["prompts"]["report_role"]).read_text(encoding="utf-8")

    agent = build_agent(
        api_key=os.environ.get("OPEN_ROUTER_KEY"),
        model=DEFAULT_MODEL,
        system_prompt=system_prompt,
        callbacks=[callback]
    )
    return agent

if __name__ == "__main__":
    logger = RunLogger()
    agent = make_agent(logger=logger, verbose=True)
    result = run_session(agent, "What is 2+2?")
    print(result)
