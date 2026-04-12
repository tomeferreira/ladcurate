"""
Logging module with structured logging for pipeline runs.
"""

import json
import logging
import hashlib
import pandas as pd
from datetime import datetime
from pathlib import Path
from langchain_core.callbacks import BaseCallbackHandler
from typeguard import typechecked


def setup_run_logger(run_dir):
    logger = logging.getLogger("streamlit_app")
    logger.setLevel(logging.DEBUG)

    handler = logging.FileHandler(run_dir / "run.log", encoding="utf-8")
    handler.setFormatter(logging.Formatter(
        "%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    ))

    logger.addHandler(handler)
    return logger

class RunLogger:
    """
    Logs all activity from a pipeline run into a structured folder.

    Folder structure created:
        
    """

    @typechecked
    def __init__(self, run_id: str | None = None, base_log_dir: str = "src\\curatedata\\logs"):
        self.run_id = self._generate_run_id() if run_id is None else run_id
        self.run_dir = Path(base_log_dir) / self.run_id
        self.start_time = datetime.now().isoformat()

        self.run_dir.mkdir(parents=True, exist_ok=True)

        self._write_json("run_summary.json", {
            "run_id": run_id,
            "start_time": self.start_time,
            "end_time": None,
            "status": "running"
        })

        self.log = setup_run_logger(self.run_dir)
        self.log.info("[Logger] Run started. Logging to: %s}", self.run_dir)

    ##############################
    #   Utility/Helper Methods   #
    ##############################

    def get_run_id(self) -> str:
        """Returns the current run ID."""
        return self.run_id

    def get_current_dataset_save_dir(self) -> str:
        """Returns the directory path where current run logs are being saved."""
        return str(f"{self.run_dir}/datasets/{self.active_dataset_id}")

    def set_active_dataset(self, file_bytes: bytes, dataset_name: str):
        """Create folder for new dataset"""
        file_hash = hashlib.md5(file_bytes).hexdigest()[:7]
        self.active_dataset_id = f"dataset_{dataset_name}_{file_hash}"
        self.dataset_version = 0
        dataset_dir = self.run_dir / "datasets" / self.active_dataset_id

        for subfolder in ["versions", "reports", "patterns", "problems",
                          "advisor", "card_filler", "data", "create_samples"]:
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

    def _write_json(self, relative_path: str, data: dict):
        """Writes a dict to a JSON file, overwriting if it exists."""
        full_path = self.run_dir / relative_path
        with open(full_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4, default=str)

    def _append_jsonl(self, relative_path: str, entry: dict):
        """Appends a dict as a single line to a .jsonl file."""
        full_path = self.run_dir / relative_path
        with open(full_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, default=str) + "\n")

    def _generate_run_id(self) -> str:
        """Generates a unique run ID based on the current timestamp."""
        return "run_" + datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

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
    def log_step_json_report(self, step: str, report: dict, iteration: int | None = None):
        """
        Saves a step's final structured output.
        """
        it_suffix = f"_{iteration}" if iteration is not None else ""

        filename_map = {
            "reports": f"{self.dataset_version}_report.json",
            "patterns": f"{self.dataset_version}_pattern_report{it_suffix}.json",
            "problems": f"{self.dataset_version}_problem_report{it_suffix}.json",
            "advisor": f"{self.dataset_version}_suggestions{it_suffix}.json"
        }
        filename = filename_map.get(step, f"{step}_output{it_suffix}.json")
        self._write_json(f"datasets/{self.active_dataset_id}/{step}/{filename}", report)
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
        self._write_json(f"datasets/{self.active_dataset_id}/{step}/{filename}", report)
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
        path = self.run_dir / "datasets" / self.active_dataset_id / "reports" / f"{version_num}_report.json"
        with open(
            path,
            "r",
            encoding="utf-8"
        ) as f:
            return json.load(f)

    @typechecked
    def load_problems_report_version(self, version_num: int):
        path = self.run_dir / "datasets" / self.active_dataset_id / "problems" / f"{version_num}_problem_report.json"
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
        arguments: dict,
        result: dict,
        reasoning: str = "",
        iteration: int | None = None
    ):
        """Appends a tool call entry to the agent's tool_calls*.jsonl file."""
        it_suffix = f"_{iteration}" if iteration is not None else ""

        entry = {
            "timestamp": datetime.now().isoformat(),
            "agent": agent,
            "tool": tool,
            "arguments": arguments,
            "result": result,
            "reasoning": reasoning
        }
        self._append_jsonl(
            f"datasets/{self.active_dataset_id}/{agent}/tool_calls{it_suffix}.jsonl",
            entry
        )

    @typechecked
    def log_human_feedback(
        self,
        agent: str,
        llm_question: dict | None,
        response: dict,
        iteration: int | None = None
    ):
        """Appends a human feedback entry to the agent's human_feedback*.jsonl file."""
        it_suffix = f"_{iteration}" if iteration is not None else ""

        entry = {
            "timestamp": datetime.now().isoformat(),
            "agent": agent,
            "llm_question": llm_question,
            "response": response
        }
        self._append_jsonl(
            f"datasets/{self.active_dataset_id}/{agent}/human_feedback{it_suffix}.jsonl",
            entry
        )


class AgentLoggerCallback(BaseCallbackHandler):
    """
    Logger callback to capture tool calls and human feedback during agent execution.
    """
    def __init__(self, logger: RunLogger, agent: str):
        self.logger = logger
        self.agent = agent
        self._pending_tool_calls = {}

    def on_tool_start(self, serialized: dict, input_str: str, *, run_id, **kwargs):
        self._pending_tool_calls[str(run_id)] = {
            "name": serialized.get("name", "unknown"),
            "args": input_str
        }

    def on_tool_end(self, output, *, run_id, **kwargs):
        pending = self._pending_tool_calls.pop(str(run_id), None)
        self.logger.log_tool_call(
            agent=self.agent,
            tool=pending["name"] if pending else "unknown",
            arguments=pending["args"] if pending else {},
            result=output if isinstance(output, dict) else {"output": str(output)}
        )
