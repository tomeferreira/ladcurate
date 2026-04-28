"""
agent.py — Data Card Filler Agent
"""

import os
from pathlib import Path
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage
from langchain.agents.middleware import wrap_tool_call
from langchain.agents import create_agent
from langgraph.errors import GraphRecursionError

import src.curatedata.llm.card_filler_agent.tools as t
from src.curatedata.utils.helpers import load_config
from src.curatedata.llm.card_filler_agent.logging_handler import AgentLogger, build_logger

load_dotenv()
config = load_config()

# ── Configuration ─────────────────────────────────────────────────────────────

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_MODEL = config["llm_agents"]["card_filler"]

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

def run_session(agent, task: str, verbose: bool = True) -> str:
    """Run a single task through the agent and return the final response."""
    n_try = 0
    while True:
        try:
            result = agent.invoke(
                {"messages": [HumanMessage(content=task)]},
                config={"recursion_limit": 100}
            )
            break
        except GraphRecursionError:
            return "(agent hit tool call limit)"
        except Exception as e:
            n_try += 1
            if verbose:
                print(f"Attempt {n_try} failed: {e}")
            if n_try > 5:
                raise Exception(f"Error during agent execution: {e}")
    messages = result.get("messages", [])
    final = messages[-1].content if messages else "(no response)"
    return final


# def interactive_session(agent) -> None:
#     """REPL-style interactive session with feedback collection at the end."""
#     print("\n" + "═" * 60)
#     print("  Data Card Agent — Interactive Session")
#     print("  Type 'quit' or 'exit' to end the session.")
#     print("═" * 60 + "\n")

#     session_history = []

#     while True:
#         try:
#             user_input = input("You: ").strip()
#         except (EOFError, KeyboardInterrupt):
#             print("\n[Session interrupted]")
#             break

#         if user_input.lower() in ("quit", "exit", "q"):
#             print("\n[Ending session]")
#             break

#         if not user_input:
#             continue

#         print("\nAgent: ", end="", flush=True)
#         response = run_session(agent, user_input)
#         print(response)
#         print()

#         session_history.append({"user": user_input, "agent": response})

#     if session_history:
#         print("\n─" * 60)
#         print("Session complete. Do you have any feedback on the agent's work?")
#         print("(Press Enter to skip)\n")
#         try:
#             feedback = input("Feedback: ").strip()
#             if feedback:
#                 t.add_feedback.invoke({
#                     "feedback": feedback,
#                     "affected_paths": [],
#                     "action_taken": "User provided end-of-session feedback."
#                 })
#                 print("✓ Feedback saved to the Data Card.")
#         except (EOFError, KeyboardInterrupt):
#             pass


def make_agent(
        card_path: str,
        report: str,
        log_file: str,
        verbose: bool = True
    ):

    t.init_tools(str(Path(card_path)), report)

    # Build logger and wire into agent
    logger = build_logger(log_file=log_file, verbose=verbose)
    callback = AgentLogger(logger=logger, verbose=verbose)

    # Build system prompt
    system_prompt = Path(config["paths"]["prompts"]["card_filler_role"]).read_text(encoding="utf-8")

    # Build agent with callbacks
    agent = build_agent(
        api_key=os.environ.get("OPEN_ROUTER_KEY"),
        model=DEFAULT_MODEL,
        system_prompt=system_prompt,
        callbacks=[callback]
    )
    return agent
