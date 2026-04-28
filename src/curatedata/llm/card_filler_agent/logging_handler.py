"""
TO BE DELETED
"""

import logging
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult


# ── Logger factory ────────────────────────────────────────────────────────────

def build_logger(
    log_file: str = "agent_calls",
    verbose: bool = False,
) -> logging.Logger:
    """
    Creates a logger that writes to both a file and stdout.
    verbose=True → DEBUG level (full inputs/outputs)
    verbose=False → INFO level (names, counts, durations)
    """
    log_file = Path(log_file + time.strftime("-%Y%m%d-%H%M%S.log"))

    level = logging.DEBUG if verbose else logging.INFO

    logger = logging.getLogger("datacard_agent")
    logger.setLevel(level)
    logger.handlers.clear()  # avoid duplicate handlers on re-runs

    fmt = logging.Formatter(
        fmt="%(asctime)s  %(levelname)-7s  %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )

    # File handler — always writes everything
    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    # Console handler — respects the level
    ch = logging.StreamHandler()
    ch.setLevel(level)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    return logger


# ── Callback handler ──────────────────────────────────────────────────────────

class AgentLogger(BaseCallbackHandler):
    """
    LangChain callback handler that logs every tool call and LLM call.

    Attach via:
        agent.invoke(input, config={"callbacks": [AgentLogger()]})
    """

    def __init__(
        self,
        logger: logging.Logger | None = None,
        log_file: str = "agent_calls",
        verbose: bool = False,
    ):
        super().__init__()
        log_file = Path(log_file + time.strftime("-%Y%m%d-%H%M%S.log"))
        self.logger = logger or build_logger(log_file=log_file, verbose=verbose)
        self.verbose = verbose
        self._session_id = uuid.uuid4().hex[:8]
        self._tool_start_times: dict[str, float] = {}
        self._llm_start_times: dict[str, float] = {}
        self._call_index = 0  # sequential call counter within session

        self.logger.info(
            f"{'─'*60}\n"
            f"          SESSION {self._session_id} started  "
            f"{datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}\n"
            f"{'─'*60}"
        )

    # ── Tool events ───────────────────────────────────────────────────────────

    def on_tool_start(
        self,
        serialized: dict[str, Any],
        input_str: str,
        *,
        run_id: uuid.UUID,
        **kwargs: Any,
    ) -> None:
        self._call_index += 1
        tool_name = serialized.get("name", "unknown_tool")
        self._tool_start_times[str(run_id)] = time.perf_counter()

        self.logger.info(
            f"[{self._call_index:03d}] TOOL CALL  ▶  {tool_name}"
        )
        if self.verbose:
            self.logger.debug(
                f"[{self._call_index:03d}] TOOL INPUT  │  {input_str}"
            )

    def on_tool_end(
        self,
        output: str,
        *,
        run_id: uuid.UUID,
        **kwargs: Any,
    ) -> None:
        elapsed = _elapsed(self._tool_start_times.pop(str(run_id), None))

        self.logger.info(
            f"[{self._call_index:03d}] TOOL END   ◀  {elapsed}"
        )
        if self.verbose:
            self.logger.debug(
                f"[{self._call_index:03d}] TOOL OUTPUT │  {_truncate(output)}"
            )

    def on_tool_error(
        self,
        error: BaseException,
        *,
        run_id: uuid.UUID,
        **kwargs: Any,
    ) -> None:
        elapsed = _elapsed(self._tool_start_times.pop(str(run_id), None))
        self.logger.error(
            f"[{self._call_index:03d}] TOOL ERROR  ✗  {elapsed}  │  {error}"
        )

    # ── LLM events ────────────────────────────────────────────────────────────

    def on_llm_start(
        self,
        serialized: dict[str, Any],
        prompts: list[str],
        *,
        run_id: uuid.UUID,
        **kwargs: Any,
    ) -> None:
        self._call_index += 1
        self._llm_start_times[str(run_id)] = time.perf_counter()
        model = (
            serialized.get("kwargs", {}).get("model_name")
            or serialized.get("name", "llm")
        )
        self.logger.info(
            f"[{self._call_index:03d}] LLM CALL   ▶  {model}"
        )
        if self.verbose and prompts:
            self.logger.debug(
                f"[{self._call_index:03d}] LLM PROMPT  │  {_truncate(prompts[0])}"
            )

    def on_llm_end(
        self,
        response: LLMResult,
        *,
        run_id: uuid.UUID,
        **kwargs: Any,
    ) -> None:
        elapsed = _elapsed(self._llm_start_times.pop(str(run_id), None))

        # Extract token usage if the model returns it
        usage = {}
        if response.llm_output:
            usage = response.llm_output.get("token_usage", {})

        usage_str = ""
        if usage:
            usage_str = (
                f"  │  prompt={usage.get('prompt_tokens', '?')}  "
                f"completion={usage.get('completion_tokens', '?')}  "
                f"total={usage.get('total_tokens', '?')} tokens"
            )

        self.logger.info(
            f"[{self._call_index:03d}] LLM END    ◀  {elapsed}{usage_str}"
        )

    def on_llm_error(
        self,
        error: BaseException,
        *,
        run_id: uuid.UUID,
        **kwargs: Any,
    ) -> None:
        elapsed = _elapsed(self._llm_start_times.pop(str(run_id), None))
        self.logger.error(
            f"[{self._call_index:03d}] LLM ERROR  ✗  {elapsed}  │  {error}"
        )

    # ── Chain events (ReAct loop steps) ──────────────────────────────────────

    def on_chain_start(
        self,
        serialized: dict[str, Any],
        inputs: dict[str, Any],
        *,
        run_id: uuid.UUID,
        **kwargs: Any,
    ) -> None:
        if self.verbose:
            name = serialized.get("id", ["chain"])[-1]
            self.logger.debug(f"       CHAIN START  ┬  {name}")

    def on_chain_end(
        self,
        outputs: dict[str, Any],
        *,
        run_id: uuid.UUID,
        **kwargs: Any,
    ) -> None:
        if self.verbose:
            self.logger.debug(f"       CHAIN END    ┴")

    # ── Session summary ───────────────────────────────────────────────────────

    def summary(self) -> str:
        return (
            f"Session {self._session_id}: "
            f"{self._call_index} total calls logged"
        )


# ── Helpers ───────────────────────────────────────────────────────────────────

def _truncate(text: str, max_chars: int = 300) -> str:
    """Truncate long strings for readable log lines."""
    text = text.strip().replace("\n", " ")
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + f"  …[+{len(text) - max_chars} chars]"


def _elapsed(start: float | None) -> str:
    if start is None:
        return "?ms"
    ms = (time.perf_counter() - start) * 1000
    return f"{ms:.0f}ms" if ms < 1000 else f"{ms/1000:.2f}s"