"""
tools.py — LangChain tools for the Report Agent.
"""


from langchain_core.tools import tool


def init_tools() -> None:
    """Call this once at startup to point the tools at your JSON file."""
    return

@tool
def test():
    """Just a test tool to verify the agent is working"""
    return "This is a test tool. It does nothing useful."

# ── Tool registry ─────────────────────────────────────────────────────────────

ALL_TOOLS = [
    test
]
