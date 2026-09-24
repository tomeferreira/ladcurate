"""
Module containing the code for the Data Card Filler Agent
"""

import streamlit as st
import json
from pathlib import Path
from dotenv import load_dotenv
from jsonschema import validate, ValidationError

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage
from langchain.agents.middleware import wrap_tool_call
from langchain.agents import create_agent
from langgraph.errors import GraphRecursionError

from src.curatedata.loggers.loggers import RunLogger, AgentLoggerCallback
import src.curatedata.llm.card_filler_agent.tools as t
from src.curatedata.utils.helpers import load_config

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

def build_agent(
        api_key: str,
        model: str,
        system_prompt: str,
        callbacks: list = None,
        temperature: float = 0
    ):
    """
        Builds a card filler agent agent with the specified configuration.
    
        Args:
            api_key (str): The API key for OpenAI.
            model (str): The model name to use for the agent.
            system_prompt (str): The system prompt to initialize the agent.
            callbacks (list, optional): A list of callback functions to attach to the agent.
            temperature (float, optional): The temperature setting for the LLM. Defaults to 0.
        Returns:
            An instance of the card filler agent.
    """
    llm = ChatOpenAI(
        model=model,
        openai_api_key=api_key,
        openai_api_base=OPENROUTER_BASE_URL,
        temperature=temperature,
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

def run_session_streamlit(
    agent, task: str, schema: dict, card_path: str,
    messages: list,
    verbose: bool = True
) -> tuple[str, list]:
    """
    Given an agent, runs a session to generate a report.
    This session may include multiple iterations between the user and the agent.
    Card validation is performed after each agent invocation.
    If the card is invalid, the agent is prompted to fix only the wrongly formatted fields.
    
    Args:
        agent: The report agent to run the session with.
        task (str): The task to be performed by the agent.
        schema (dict): The JSON schema to validate the card against.
        card_path (str): The path to the card JSON file.
        messages (list): The list of messages to be used in the session.
        verbose (bool, optional): Whether to enable verbose logging. Defaults to True.
    Returns:
        str: The generated report as a string.
    """

    messages = messages + [HumanMessage(content=task)]
    n_try = 0
    summary = ""

    while True:
        try:
            result = agent.invoke(
                {"messages": messages},
                config={"recursion_limit": 500}
            )
            last_msg = result["messages"][-1]
            summary = (summary + "\n\n" if summary else "") + last_msg.content
            messages = result["messages"]

        except GraphRecursionError:
            return "(agent hit tool call limit)", messages
        except Exception:
            n_try += 1
            if n_try > 5:
                raise
            continue

        try:
            with open(card_path, "r", encoding="utf-8") as f:
                card = json.load(f)
            validate(instance=card, schema=schema)
            return summary, messages

        except (ValidationError, json.JSONDecodeError) as e:
            n_try += 1
            if n_try > 50:
                return f"(agent failed after {n_try} attempts)", messages

            last_agent_msg = result["messages"][-1]
            messages = messages + [
                last_agent_msg,
                HumanMessage(
                    content=(
                        f"The card JSON is now invalid. Validation error:\n{e}\n\n"
                        "Please call set_card_field again to fix only the wrongly "
                        "formatted field(s). "
                        "Do not rewrite the whole card."
                    )
                )
            ]
            if verbose:
                print(f"Validation error, retrying... (attempt {n_try})\n{e}\n")

def run_session(agent, task: str, schema: dict, card_path: str, verbose: bool = True) -> str:
    """
    Given an agent, runs a session to generate a report.
    Card validation is performed after each agent invocation.
    If the card is invalid, the agent is prompted to fix only the wrongly formatted fields.
    
    Args:
        agent: The report agent to run the session with.
        task (str): The task to be performed by the agent.
        schema (dict): The JSON schema to validate the card against.
        card_path (str): The path to the card JSON file.
        verbose (bool, optional): Whether to enable verbose logging. Defaults to True.
    Returns:
        str: The generated report as a string.
    """
    messages = [HumanMessage(content=task)]
    n_try = 0

    summary = ""

    while True:
        try:
            result = agent.invoke(
                {"messages": messages},
                config={"recursion_limit": 500}
            )

            if summary == "":
                summary = result["messages"][-1].content
            else:
                summary += "\n\n" + result["messages"][-1].content
        except GraphRecursionError:
            return "(agent hit tool call limit)"
        except Exception:
            n_try += 1
            if n_try > 5:
                raise
            continue

        # Check validity of the card after the agent ran
        try:
            with open(card_path, "r", encoding="utf-8") as f:
                card = json.load(f)
            validate(instance=card, schema=schema)
            return summary

        except (ValidationError, json.JSONDecodeError) as e:
            n_try += 1
            if n_try > 100:
                return f"(agent failed to produce a valid card after {n_try} attempts)"

            # Append the agent's last response + a correction request
            # so it has full context of what it did wrong
            last_agent_msg = result["messages"][-1]
            messages = [
                last_agent_msg,
                HumanMessage(
                    content=(
                        f"The card JSON is now invalid. Validation error:\n{e}\n\n"
                        "Please call set_card_field again to fix only the "
                        "wrongly formated field(s). "
                        "Do not rewrite the whole card."
                        )
                    )
                ]
            if verbose:
                print(f"Validation error, retrying... (attempt {n_try})\n{e}\n")
                print(messages)

def make_agent(
        card_path: str,
        report: str,
        logger: RunLogger,
        mode: str = "strict", # or "liberty"
        verbose: bool = True
    ):
    """
    Initilizes the tools, logging and builds the card filler agent.
    
    Args:
        card_path (str): The path to the card JSON file.
        report (str): The report to be used by the agent.
        logger (RunLogger): The logger instance for logging agent activities.
        mode (str, optional): The mode of the agent, either "strict" or "liberty". \
                              Defaults to "strict".
        verbose (bool, optional): Whether to enable verbose logging. Defaults to True.
    Returns:
        An instance of the report agent.
    """

    t.init_tools(str(Path(card_path)), report)

    callback = AgentLoggerCallback(
            logger=logger,
            agent="card_filler",
            verbose=verbose
        )

    system_prompt = Path(
        config["paths"]["prompts"]["card_filler_role"][mode]
    ).read_text(encoding="utf-8")

    agent = build_agent(
        api_key=st.secrets["OPEN_ROUTER_KEY"],
        model=DEFAULT_MODEL,
        system_prompt=system_prompt,
        callbacks=[callback],
        temperature=0.7 if mode == "liberty" else 0
    )
    return agent
