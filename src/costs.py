from abc import ABC, abstractmethod

import numpy as np
from numpy.typing import NDArray


class CostFunction(ABC):
    @abstractmethod
    def regular(
        self, expected: NDArray[np.float32], actual: NDArray[np.float32]
    ) -> np.float32:
        pass

    @abstractmethod
    def derivative(
        self, expected: NDArray[np.float32], actual: NDArray[np.float32]
    ) -> NDArray[np.float32]:
        pass


class MSE(CostFunction):
    def regular(
        self, expected: NDArray[np.float32], actual: NDArray[np.float32]
    ) -> np.float32:
        return 0.5 * np.sum((expected - actual) ** 2)

    def derivative(
        self, expected: NDArray[np.float32], actual: NDArray[np.float32]
    ) -> NDArray[np.float32]:
        return expected - actual
