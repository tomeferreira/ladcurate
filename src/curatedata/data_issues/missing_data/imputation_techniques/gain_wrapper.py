from typing import Tuple
from .base_wrapper import ImputerWrapper, ImputerRequiredDataset
from .gain import GAIN
import numpy as np


class WrapperGAIN(ImputerWrapper):

    def __init__(self):
        super().__init__()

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

        gain_parameters = {'batch_size': 64,
                           'hint_rate': 0.9,
                           'alpha': 100,
                           'iterations': 200}

        self._model = GAIN()
        self._model.train(train_data, gain_parameters)
        self._end_fit()

    def transform(self, dataset):
        if not self._fitted:
            raise RuntimeError("The fit method must be called before transform.")
        test_data = dataset.to_numpy().astype(np.float32)
        dataset.iloc[:, :] = self._model.predict(test_data)[:, :]
        return dataset
