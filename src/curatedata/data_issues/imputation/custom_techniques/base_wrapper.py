from abc import abstractmethod
from enum import Enum
from typing import Tuple


class ImputerRequiredDataset(Enum):
    COMPLETE = "complete"
    TRAIN = "train"
    VALIDATION = "validation"
    TEST = "test"
    COMPLETE_MD = "complete-md"
    TRAIN_MD = "train-md"
    VALIDATION_MD = "validation-md"
    TEST_MD = "test-md"
    COMPLETE_PRE_IMP = "complete-pre-imp"
    TRAIN_PRE_IMP = "train-pre-imp"
    VALIDATION_PRE_IMP = "validation-pre-imp"
    TEST_PRE_IMP = "test-pre-imp"


class ImputerWrapper:

    def __init__(self):
        self._model = None
        self._fitted = False

    def _end_fit(self):
        self._fitted = True

    @staticmethod
    def name() -> str:
        pass

    @abstractmethod
    def required_fit_data(self) -> Tuple[ImputerRequiredDataset, ...]:
        pass

    @abstractmethod
    def required_transform_data(self) -> Tuple[ImputerRequiredDataset, ...]:
        pass

    def required_mask_data(self) -> ImputerRequiredDataset:
        return self.required_transform_data()[0]

    @abstractmethod
    def fit(self, datasets, categorical_features, parameters):
        pass

    def transform(self, dataset):
        if not self._fitted:
            raise RuntimeError("The fit method must be called before transform.")
        return self._model.transform(dataset)
