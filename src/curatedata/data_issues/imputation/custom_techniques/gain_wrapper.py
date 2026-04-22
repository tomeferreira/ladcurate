from typing import Tuple
from .base_wrapper import ImputerWrapper, ImputerRequiredDataset
from .gain import GAIN
import numpy as np
import tensorflow.compat.v1 as tf


class WrapperGAIN(ImputerWrapper):

    def __init__(self):
        super().__init__()
        self.batch_size = 64
        self.hint_rate = 0.9
        self.alpha = 100
        self.iterations = 200

    @staticmethod
    def name() -> str:
        return "GAIN"

    def required_fit_data(self) -> Tuple[ImputerRequiredDataset, ...]:
        return ImputerRequiredDataset.TRAIN_MD,

    def required_transform_data(self) -> Tuple[ImputerRequiredDataset, ...]:
        return ImputerRequiredDataset.TEST_MD,

    def required_mask_data(self):
        return ImputerRequiredDataset.TEST_MD

    def fit(self, dataset):
        train_data = dataset.to_numpy().astype(np.float32)

        gain_parameters = {"batch_size": self.batch_size,
                           "hint_rate": self.hint_rate,
                           "alpha": self.alpha,
                           "iterations": self.iterations}

        self._model = GAIN()
        self._model.train(train_data, gain_parameters)
        self._end_fit()

    def transform(self, dataset):
        if not self._fitted:
            raise RuntimeError("The fit method must be called before transform.")
        test_data = dataset.to_numpy().astype(np.float32)
        dataset.iloc[:, :] = self._model.predict(test_data)[:, :]
        return dataset

    def fit_transform(self, dataset):
        self.fit(dataset)
        return self.transform(dataset)

    def cleanup(self):
        """Explicitly free TensorFlow resources created by the underlying model.

        Call this when you are done using the fitted `WrapperGAIN` instance.
        """
        try:
            sess = getattr(self._model, 'sess', None)
            if sess is not None:
                try:
                    sess.close()
                except Exception:
                    pass
        except Exception:
            pass

        try:
            tf.reset_default_graph()
        except Exception:
            pass

    def __del__(self):
        try:
            self.cleanup()
        except Exception:
            pass

    def set_params(self, **params):
        for param, value in params.items():
            if param == "batch_size":
                self.batch_size = value
            elif param == "hint_rate":
                self.hint_rate = value
            elif param == "alpha":
                self.alpha = value
            elif param == "iterations":
                self.iterations = value

    def get_params(self, deep=False):
        return {"batch_size": self.batch_size,
                "hint_rate": self.hint_rate,
                "alpha": self.alpha,
                "iterations": self.iterations}
