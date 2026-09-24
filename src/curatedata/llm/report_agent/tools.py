"""
Module containing the LangChain tools for the Report Agent.
"""


from langchain_core.tools import tool

_central_node = None
_pattern_report: str | None = None
_environment_structure: str | None = None
doc_sections = dict()

def init_tools(
        central_node,
        pattern_report: str | None,
        environment_structure: str | None
    ) -> None:
    """Call this once at startup to point the tools at your JSON file."""
    global _pattern_report, _environment_structure, _central_node
    _central_node = central_node
    _pattern_report = pattern_report
    _environment_structure = environment_structure
    return

@tool
def set_doc_sections(sections: dict):
    """
    Set the sections of the report.
    The sections dict should have the format:
    {
        "Section Name": "Section content in HTML format",
        ...
    }
    """
    global doc_sections
    doc_sections = sections

@tool
def set_doc_section(section_name: str, content: str):
    """
    Set the content of a specific section of the report.
    The content MUST be in an HTML format suitable for direct inclusion in the final report.
    It MUST follow the formatting guidelines provided in "Output format" in the prompt.
    """
    global doc_sections
    if doc_sections is None:
        doc_sections = {}
    doc_sections[section_name] = content

@tool
def get_environment_structure():
    """Get the environment structure as a string."""
    return _environment_structure

@tool
def get_pattern_report():
    """Get the pattern report as an HTML string."""
    return _pattern_report

@tool
def get_node_stats(node_name: str):
    """
    Get stats for a specific node.
    The node_name should be in the format: "Regional_Node_Name.Local_Node_Name"
    """
    regional_node, local_node = node_name.split(".")
    return _central_node.get_stats_for_node(regional_node, local_node)

# ── Tool registry ─────────────────────────────────────────────────────────────

ALL_TOOLS = [
    set_doc_sections,
    set_doc_section,
    get_environment_structure,
    get_pattern_report,
    get_node_stats,
]
