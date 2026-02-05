import pandas as pd
import problexity as pbx
import numpy as np

from .models import DatasetStatistics

def _missing_statistics(df: pd.DataFrame) -> tuple[dict[str, int], dict[str,float]]:
    missing_count = df.isna().sum().to_dict()
    missing_pct = (df.isna().sum() / len(df)).to_dict()
    return missing_count, missing_pct

def _summarize_numeric(df: pd.DataFrame) -> dict[str, dict[str, float]]:
    return (
        df.select_dtypes(include="number")
        .describe()
        .transpose()
        .to_dict(orient="index")
    )

def _count_classes(df: pd.DataFrame, target: str) -> int:
    return len(df[target].unique())

def _complexity_metrics(df: pd.DataFrame, target: str) -> dict[str, float]:
	x = df.drop([target],axis=1)
	y = df[target]

	cc = pbx.ComplexityCalculator()
	cc.fit(np.asarray(x), np.asarray(y))
    
	metrics = list(cc._metrics())
	values = list(cc.complexity)
      
	return dict(zip(metrics, values))

def fetch_statistics(df: pd.DataFrame, target: str = None) -> DatasetStatistics:
	"""
	Compute statistics of a dataset.

	Parameters
	----------
	df : pd.DataFrame
		Input dataset.

	Returns
	-------
	DatasetStatistics
		Computed dataset statistics.
	"""

	n_rows, n_features = df.shape

	feature_types = {
		col: dtype.name
		for col, dtype in df.dtypes.items()
	}

	missing_values_count, missing_values_percentage = _missing_statistics(df)

	numeric_summary = _summarize_numeric(df)

	n_classes = None
	complexity_metrics = None
	if target is not None:
		n_classes = _count_classes(df,target)
		complexity_metrics = _complexity_metrics(df,target)


	return DatasetStatistics(
		n_rows = n_rows,
		n_features = n_features,
		feature_types = feature_types,
		missing_values_count = missing_values_count,
		missing_values_percentage = missing_values_percentage,
		numeric_summary = numeric_summary,
        n_classes = n_classes,
        complexity_metrics = complexity_metrics,
	)