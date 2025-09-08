from abc import ABC, abstractmethod

import numpy as np


class CostFunction(ABC):
    @abstractmethod
    def regular(self, expected: np.ndarray, actual: np.ndarray) -> float:
        pass

    @abstractmethod
    def derivative(self, expected: np.ndarray, actual: np.ndarray) -> np.ndarray:
        pass


class MSE(CostFunction):
    def regular(self, expected: np.ndarray, actual: np.ndarray) -> float:
        return 0.5 * np.sum((expected - actual) ** 2)

    def derivative(self, expected: np.ndarray, actual: np.ndarray) -> np.ndarray:
        return actual - expected
