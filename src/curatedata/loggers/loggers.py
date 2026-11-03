"""
Logging module with structured logging for pipeline runs.
"""
import time
import json
import logging
import hashlib
import shutil
import pandas as pd
from datetime import datetime
from pathlib import Path
from langchain_core.callbacks import BaseCallbackHandler
from typeguard import typechecked

@typechecked
def setup_run_logger(run_dir, node_id: str | None = None) -> logging.Logger:
    """
    Sets up a logger that writes to both console and a file in the run directory.

    Args:
        run_dir (Path): The directory where the log file will be saved.
        node_id (str | None): Optional identifier for the node, used in the logger name.
    Returns:
        logging.Logger: Configured logger instance.
    """
    logger_name = f"streamlit_app_{node_id}" if node_id else "streamlit_app"
    logger = logging.getLogger(logger_name)
    logger.setLevel(logging.DEBUG)

    for h in logger.handlers[:]:
        h.close()
        logger.removeHandler(h)

    logger.propagate = False

    handler = logging.FileHandler(run_dir / "run.log", encoding="utf-8")
    fmt = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    handler.setFormatter(fmt)

    ch = logging.StreamHandler()
    ch.setLevel(logging.DEBUG)
    ch.setFormatter(fmt)

    logger.addHandler(ch)
    logger.addHandler(handler)
    return logger

# --- Helpers ---

@typechecked
def _truncate(text, max_chars: int = 300) -> str:
    """Truncate long strings for readable log lines."""
    text = str(text).strip().replace("\n", " ")
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + f"  …[+{len(text) - max_chars} chars]"

@typechecked
def _elapsed(start: float | None) -> str:
    if start is None:
        return "?ms"
    ms = (time.perf_counter() - start) * 1000
    return f"{ms:.0f}ms" if ms < 1000 else f"{ms/1000:.2f}s"

# --- Classes ---

class RunLogger:
    """
    Logs all activity from a pipeline run into a structured folder.
    """

    @typechecked
    def __init__(
        self,
        run_id: str | None = None,
        base_log_dir: str = "src/curatedata/logs",
        node_id: str | None = None
    ):
        self.run_id = self._generate_run_id() if run_id is None else run_id
        self.node_id = node_id

        if node_id is not None:
            self.run_dir = Path(base_log_dir) / self.run_id / f"node_{node_id}"
        else:
            self.run_dir = Path(base_log_dir) / self.run_id

        self.start_time = datetime.now().isoformat()

        self.run_dir.mkdir(parents=True, exist_ok=True)

        self._write_json("run_summary.json", {
            "run_id": self.run_id,
            "start_time": self.start_time,
            "end_time": None,
            "status": "running"
        })

        self.log = setup_run_logger(self.run_dir, node_id)
        self.log.info("[Logger] Run started. Logging to: %s", self.run_dir)

    ##############################
    #   Utility/Helper Methods   #
    ##############################

    @typechecked
    def get_run_id(self) -> str:
        """Returns the current run ID."""
        return self.run_id

    @typechecked
    def get_current_dataset_save_dir(self) -> str:
        """Returns the directory path where current run logs are being saved."""
        return str(f"{self.run_dir}/datasets/{self.active_dataset_id}")

    @typechecked
    def set_active_dataset(self, file_bytes: bytes, dataset_name: str):
        """Create folder for new dataset"""
        file_hash = hashlib.md5(file_bytes).hexdigest()[:7]
        self.active_dataset_id = f"dataset_{dataset_name}_{file_hash}"
        self.dataset_version = 0
        dataset_dir = self.run_dir / "datasets" / self.active_dataset_id

        for subfolder in ["versions", "reports", "patterns", "problems",
                          "card_filler", "data", "create_samples"]:
            (dataset_dir / subfolder).mkdir(parents=True, exist_ok=True)

        # Write dataset summary
        self._write_json(f"datasets/{self.active_dataset_id}/dataset_summary.json", {
            "name": dataset_name,
            "file_hash": file_hash,
            "upload_time": datetime.now().isoformat(),
        })

    def finalize(self):
        """Call at the end of the pipeline. Saves data card and closes the run summary."""

        self._write_json("run_summary.json", {
            "run_id": self.run_id,
            "start_time": self.start_time,
            "end_time": datetime.now().isoformat(),
            "status": "completed"
        })

        self.log.info("[Logger] Run finalized. Outputs in: %s", self.run_dir)

    def close(self):
        """Detach and close this logger's handlers, releasing the log file lock."""
        for handler in self.log.handlers[:]:
            handler.close()
            self.log.removeHandler(handler)

    def delete_run(self):
        """Deletes the entire run folder and all its contents."""
        self.close()
        shutil.rmtree(self.run_dir)
        logging.getLogger(__name__).info("[Logger] Run deleted: %s", self.run_dir)

    @typechecked
    def _write_json(self, relative_path: str, data):
        """Writes a dict to a JSON file, overwriting if it exists."""
        full_path = self.run_dir / relative_path
        with open(full_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4, default=str)

    @typechecked
    def _append_jsonl(self, relative_path: str, entry: dict):
        """Appends a dict as a single line to a .jsonl file."""
        full_path = self.run_dir / relative_path
        with open(full_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, default=str) + "\n")

    @typechecked
    def _write_text(self, relative_path: str, content: str):
        """Writes plain text content to a file, overwriting if it exists."""
        full_path = self.run_dir / relative_path
        with open(full_path, "w", encoding="utf-8") as f:
            f.write(content)

    @typechecked
    def _generate_run_id(self) -> str:
        """Generates a unique run ID based on the current timestamp."""
        return "run_" + datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    @typechecked
    def _load_versions_index(self) -> list:
        """Loads the versions index for the active dataset, 
        or returns empty list if it doesn't exist."""
        path = self.get_current_dataset_save_dir() + "/" + "versions/versions_index.json"
        index_path = Path(path)
        if not index_path.exists():
            return []
        with open(index_path, "r", encoding="utf-8") as f:
            return json.load(f)

    #######################
    #   General Methods   #
    #######################

    @typechecked
    def log_step_json_report(
        self,
        step: str,
        report: dict,
        path: str | None = None,
        iteration: int | None = None
    ):
        """
        Saves a step's final structured output.
        """
        it_suffix = f"_{iteration}" if iteration is not None else ""

        if path is None:
            filename_map = {
                "reports": f"{self.dataset_version}_report{it_suffix}.json",
                "patterns": f"{self.dataset_version}_pattern_report{it_suffix}.json",
                "problems": f"{self.dataset_version}_problem_report{it_suffix}.json"
            }
            filename = filename_map.get(step, f"{step}_output{it_suffix}.json")
            self._write_json(f"datasets/{self.active_dataset_id}/{step}/{filename}", report)
        else:
            self._write_json(path, report)
        self.log.info("[Logger] %s report saved.", step)

    @typechecked
    def log_step_md_report(self, step: str, report: str):
        """
        Saves a step's final structured output.
        """
        filename_map = {
            "card_filler": "data_card.md"
        }
        filename = filename_map.get(step, f"{step}_output.md")
        self._write_text(f"datasets/{self.active_dataset_id}/{step}/{filename}", report)
        self.log.info("[Logger] %s report saved.", step)

    ###############################
    #   Dataset Related Methods   #
    ###############################

    @typechecked
    def save_dataset_version(self, df, label: str, transformation: dict | None = None):
        """Saves a new dataset version to disk and updates the index."""
        self.dataset_version += 1
        index = self._load_versions_index()
        filename = f"v{self.dataset_version}_{label.replace(' ', '_')}.parquet"

        df[df.select_dtypes(include=["bool", "boolean", "object"]).columns] = df.select_dtypes(include=["bool", "boolean", "object"]).astype("string")
        df.to_parquet(
            (self.get_current_dataset_save_dir() + "/" + f"versions/{filename}"),
            index=False
        )

        index.append({
            "version": self.dataset_version,
            "label": label,
            "timestamp": datetime.now().isoformat(),
            "file": filename,
            "transformation": transformation
        })
        self._write_json(f"datasets/{self.active_dataset_id}/versions/versions_index.json", index)
        return

    @typechecked
    def load_dataset_version(self, version_num: int):
        """Loads a dataset version from disk back into memory."""
        index = self._load_versions_index()
        entry = next(e for e in index if e["version"] == version_num)
        path = self.run_dir / "datasets" / self.active_dataset_id / "versions" / entry['file']
        return pd.read_parquet(path)

    @typechecked
    def load_report_version(self, version_num: int):
        path = (
            self.run_dir / "datasets" / self.active_dataset_id / "reports" / f"{version_num}_report.json"
        )
        with open(
            path,
            "r",
            encoding="utf-8"
        ) as f:
            return json.load(f)

    @typechecked
    def load_problems_report_version(self, version_num: int):
        path = (
            self.run_dir / "datasets" / self.active_dataset_id / "problems" / f"{version_num}_problem_report.json"
        )
        with open(
            path,
            "r",
            encoding="utf-8"
        ) as f:
            return json.load(f)["content"]["response"]

    @typechecked
    def log_transformation(
            self,
            operation: str,
            operation_specific_logs: dict | None = None,
            reason: str = ""
        ):
        if operation_specific_logs is not None:
            entry = {
                "timestamp": datetime.now().isoformat(),
                "operation": operation,
                "operation specific": operation_specific_logs,
                "reason": reason
            }
        else:
            entry = {
                "timestamp": datetime.now().isoformat(),
                "operation": operation,
                "reason": reason
            }
        self._append_jsonl(f"datasets/{self.active_dataset_id}/data/transformations.jsonl", entry)

    ##############################
    #   Agent Specific Methods   #
    ##############################

    @typechecked
    def log_tool_call(
        self,
        agent: str,
        tool: str,
        arguments,
        elapsed: str,
        result: dict,
        reasoning: str = "",
        path: str | None = None
    ):
        """Appends a tool call entry to the agent's tool_calls*.jsonl file."""

        entry = {
            "timestamp": datetime.now().isoformat(),
            "agent": agent,
            "tool": tool,
            "arguments": arguments,
            "result": result,
            "elapsed": elapsed,
            "reasoning": reasoning
        }
        if path is None:
            self._append_jsonl(
                f"datasets/{self.active_dataset_id}/{agent}/tool_calls.jsonl",
                entry
            )
        else:
            self._append_jsonl(
                path,
                entry
            )

    @typechecked
    def log_human_feedback(
        self,
        agent: str,
        llm_question: dict | None,
        response: dict,
    ):
        """Appends a human feedback entry to the agent's human_feedback.jsonl file."""

        entry = {
            "timestamp": datetime.now().isoformat(),
            "agent": agent,
            "llm_question": llm_question,
            "response": response
        }
        self._append_jsonl(
            f"datasets/{self.active_dataset_id}/{agent}/human_feedback.jsonl",
            entry
        )

class AgentLoggerCallback(BaseCallbackHandler):
    """
    Logger callback to capture tool calls and human feedback during agent execution.
    """
    def __init__(self, logger: RunLogger, agent: str, verbose: bool = False):
        super().__init__()

        self.logger = logger
        self.log = logger.log
        self.agent = agent
        self.verbose = verbose
        self._pending_tool_calls = {}
        self._pending_llm_calls = {}
        self._call_index = 0

    # ── Tool events ───────────────────────────────────────────────────────────

    def on_tool_start(
        self,
        serialized: dict,
        input_str: str,
        *,
        run_id,
        **kwargs
    ) -> None:
        self._call_index += 1
        self._pending_tool_calls[str(run_id)] = {
            "name": serialized.get("name", "unknown"),
            "start_time": time.perf_counter(),
            "args": input_str
        }
        self.log.info(
            "[%03d] TOOL CALL  ▶  %s", self._call_index, serialized.get("name", "unknown")
        )
        if self.verbose:
            self.log.debug("[%03d] TOOL INPUT  │  %s", self._call_index, input_str)

    def on_tool_end(
        self,
        output,
        *,
        run_id,
        **kwargs
    ) -> None:
        pending = self._pending_tool_calls.pop(str(run_id), None)
        elapsed = _elapsed(pending["start_time"]) if pending else "?ms"
        self.logger.log_tool_call(
            agent=self.agent,
            tool=pending["name"] if pending else "unknown",
            arguments=pending["args"] if pending else {},
            elapsed = elapsed,
            result=output if isinstance(output, dict) else {"output": str(output)},
            path="tool_call.jsonl" if self.agent=="report" else None
        )
        self.log.info(
            f"[{self._call_index:03d}] TOOL END   ◀  {elapsed}"
        )
        if self.verbose:
            self.log.debug("[%03d] TOOL OUTPUT │  %s", self._call_index, _truncate(output))

    def on_tool_error(
        self,
        error: BaseException,
        *,
        run_id,
        **kwargs
    ) -> None:
        pending = self._pending_tool_calls.pop(str(run_id), None)
        elapsed = _elapsed(pending["start_time"]) if pending else "?ms"
        self.log.error(
            f"[{self._call_index:03d}] TOOL ERROR  ✗  {elapsed}  │  {error}"
        )

    # ── LLM events ────────────────────────────────────────────────────────────

    def on_llm_start(
        self,
        serialized: dict,
        prompts: list[str],
        *,
        run_id,
        **kwargs
    ) -> None:
        self._call_index += 1
        model = (
            serialized.get("kwargs", {}).get("model_name")
            or serialized.get("name", "llm")
        )
        self._pending_llm_calls[str(run_id)] = {
            "model": model,
            "start_time": time.perf_counter(),
        }
        self.log.info("[%03d] LLM CALL   ▶  %s", self._call_index, model)
        if self.verbose and prompts:
            self.log.debug("[%03d] LLM PROMPT  │  %s", self._call_index, _truncate(prompts[0]))

    def on_llm_end(
        self,
        response,
        *,
        run_id,
        **kwargs
     ) -> None:
        pending = self._pending_llm_calls.pop(str(run_id), None)
        elapsed = _elapsed(pending["start_time"]) if pending else "?ms"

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

        self.log.info(
            f"[{self._call_index:03d}] LLM END    ◀  {elapsed}{usage_str}"
        )

    def on_llm_error(
        self,
        error: BaseException,
        *,
        run_id,
        **kwargs
    ) -> None:
        pending = self._pending_llm_calls.pop(str(run_id), None)
        elapsed = _elapsed(pending["start_time"]) if pending else "?ms"
        self.log.error(
            f"[{self._call_index:03d}] LLM ERROR  ✗  {elapsed}  │  {error}"
        )

    # ── Chain events (ReAct loop steps) ──────────────────────────────────────

    def on_chain_start(
        self,
        serialized: dict,
        inputs: dict,
        *,
        run_id,
        **kwargs,
    ) -> None:
        if self.verbose:
            self.log.debug("       CHAIN START  ┬ ")

    def on_chain_end(
        self,
        outputs: dict,
        *,
        run_id,
        **kwargs,
    ) -> None:
        if self.verbose:
            self.log.debug("       CHAIN END    ┴")

    # ── Session summary ───────────────────────────────────────────────────────

    def summary(self) -> str:
        return f"{self._call_index} total calls logged"

class FederatedSession:
    """
    Coordinates a simulated federated run across multiple nodes.
    Owns the shared run_id and writes a top-level session summary.
    """
    @typechecked
    def __init__(self, base_log_dir: str = "src/curatedata/logs"):
        self.run_id = "run_" + datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self.n_nodes = 0
        self.base_log_dir = base_log_dir
        self.session_dir = Path(base_log_dir) / self.run_id

        self.session_dir.mkdir(parents=True, exist_ok=True)

        self.log = setup_run_logger(self.session_dir)
        self._write_session_summary("running")

    @typechecked
    def create_node_logger(self, node_id: str) -> RunLogger:
        """Instantiate a fully independent RunLogger scoped to this node."""
        self.n_nodes += 1
        return RunLogger(
            run_id=self.run_id,
            base_log_dir=self.base_log_dir,
            node_id=node_id
        )

    def finalize(self):
        self._write_session_summary("completed")

    @typechecked
    def _write_session_summary(self, status: str):
        summary = {
            "run_id": self.run_id,
            "mode": "federated",
            "n_nodes": self.n_nodes,
            "start_time": datetime.now().isoformat(),
            "status": status
        }
        with open(self.session_dir / "federated_summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=4)

    @typechecked
    def delete_session(self):
        """Deletes the entire session folder and all its contents."""
        shutil.rmtree(self.session_dir)
