"""
Module for generating and simplifying profiling reports using ydata_profiling.
"""
import json
import pandas as pd
import numpy as np
import ydata_profiling as yd
from typeguard import typechecked

def _sanitize(obj):
    """
    Recursively converts all non-serializable types to plain Python types.
    """
    if isinstance(obj, pd.DataFrame):
        return {col: {str(k): round(float(v), 3) for k, v in obj[col].items()}
                for col in obj.columns}
    if isinstance(obj, pd.Series):
        return {str(k): _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, np.ndarray):
        return [_sanitize(i) for i in obj.tolist()]
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return round(float(obj), 3)
    if isinstance(obj, float):
        return round(obj, 3)
    if isinstance(obj, tuple):
        return [_sanitize(i) for i in obj]
    if isinstance(obj, dict):
        return {str(k): _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize(i) for i in obj]
    if obj is None:
        return None
    return obj

@typechecked
def _simplify_report(report_descriptor: dict) -> dict:
    """
    Simplifies the profiling report descriptor by removing unnecessary keys and sanitizing the data.
    """
    remove_keys = {"value_counts_without_nan", "value_counts_index_sorted"}

    slimmed = {}
    for col, stats in report_descriptor["variables"].items():
        slimmed[col] = {
            k: _sanitize(v)
            for k, v in stats.items()
            if k not in remove_keys
        }

    simplified_report = {
        "variables": slimmed,
        "correlations": _sanitize(report_descriptor["correlations"]),
        "alerts": _sanitize(report_descriptor["alerts"])
    }
    return simplified_report

@typechecked
def get_ydataprofiling_report_summary(
        df: pd.DataFrame,
        schema: dict | None = None,
        sensitive: bool = False
    ) -> tuple[yd.ProfileReport, str]:
    """
    Generates a profiling report using ydata_profiling and returns a simplified JSON summary.

    Args:
        df (pd.DataFrame): The DataFrame to profile.
        schema (dict | None): Optional schema for the profiling report.
        sensitive (bool): Whether to include sensitive information in the report.
    Returns:
        tuple[yd.ProfileReport, str]: A tuple containing the full profiling report \
            and a simplified JSON summary.
    """
    if schema is not None:
        report = yd.ProfileReport(
            df,
            title="Dataset Profiling Report",
            type_schema=schema,
            sensitive=sensitive
        )
    else:
        report = yd.ProfileReport(
            df,
            title="Dataset Profiling Report",
            sensitive=sensitive
        )
    report_descriptor = json.loads(report.to_json())
    report_send = _simplify_report(report_descriptor)
    return report, json.dumps(report_send, separators=(",", ":"))
