"""Sklearn-like wrappers for custom imputation techniques.

This module provides a thin scikit-learn style wrapper around the
GAIN implementation so it can be used interchangeably with other
imputers that expose `fit` and `transform`.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from .GAIN.gain import gain


class GAINImputer:
    """Scikit-learn style wrapper for the GAIN imputation function.

    Notes:
    - `fit` will train GAIN on the provided data and cache the imputed
      result for that training set.
    - `transform` will impute any given dataset by running GAIN on the
      provided data. If `transform` receives the exact same dataframe
      (same shape, index and columns) that was passed to `fit`, the
      cached imputed result is returned.

    Parameters
    ----------
    batch_size: int
        GAIN `batch_size` parameter.
    hint_rate: float
        GAIN `hint_rate` parameter.
    alpha: float
        GAIN `alpha` parameter.
    iterations: int
        Number of training iterations for GAIN.
    random_state: Optional[int]
        If provided, sets `numpy.random.seed` before running GAIN.
    """

    def __init__(
        self,
        batch_size: int = 128,
        hint_rate: float = 0.9,
        alpha: float = 100.0,
        iterations: int = 10000,
        random_state: Optional[int] = None,
    ) -> None:
        self.batch_size = int(batch_size)
        self.hint_rate = float(hint_rate)
        self.alpha = float(alpha)
        self.iterations = int(iterations)
        self.random_state = random_state

        self._is_fitted = False
        self._imputed_train_array: Optional[np.ndarray] = None

    def _make_params(self) -> dict:
        return {
            "batch_size": self.batch_size,
            "hint_rate": self.hint_rate,
            "alpha": self.alpha,
            "iterations": self.iterations,
        }

    def fit_transform(self, x, y=None):
        """Impute missing values in x and return a numpy array."""
        if isinstance(x, pd.DataFrame):
            x_df = x.copy()
            x_arr = x_df.to_numpy(dtype=float)
        else:
            x_df = None
            x_arr = np.asarray(x, dtype=float)

        if self.random_state is not None:
            np.random.seed(self.random_state)

        params = self._make_params()
        imputed = gain(x_arr, params)

        return np.asarray(imputed)

    def get_params(self):
        return {
            "batch_size": self.batch_size,
            "hint_rate": self.hint_rate,
            "alpha": self.alpha,
            "iterations": self.iterations,
            "random_state": self.random_state
        }

    def set_params(self, **params):
        for k, v in params.items():
            if not hasattr(self, k):
                raise ValueError(f"Unknown parameter {k}")
            setattr(self, k, v)
        return self


__all__ = ["GAINImputer"]

