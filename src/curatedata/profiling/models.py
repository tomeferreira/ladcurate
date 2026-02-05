from dataclasses import dataclass

@dataclass(frozen=True)
class DatasetStatistics:
    n_rows: int
    n_features: int
    feature_types: dict[str, str]
    missing_values_count: dict[str, int]
    missing_values_percentage: dict[str, float]
    numeric_summary: dict[str, dict[str, float]]
    n_classes: int | None = None
    complexity_metrics: dict[str, float] | None = None