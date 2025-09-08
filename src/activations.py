from abc import ABC, abstractmethod

import numpy as np
from numpy.typing import NDArray


class ActivationFunction(ABC):
    @abstractmethod
    def regular(self, x: NDArray[np.float32]) -> NDArray[np.float32]:
        pass

    @abstractmethod
    def derivative(self, x: NDArray[np.float32]) -> NDArray[np.float32]:
        pass


class Sigmoid(ActivationFunction):
    def regular(self, x: NDArray[np.float32]) -> NDArray[np.float32]:
        return (1 / (1 + np.exp(-x))).astype(np.float32)

    def derivative(self, x: NDArray[np.float32]) -> NDArray[np.float32]:
        s = self.regular(x)
        return s * (1 - s)


class ReLU(ActivationFunction):
    def regular(self, x: NDArray[np.float32]) -> NDArray[np.float32]:
        return np.maximum(0, x)

    def derivative(self, x: NDArray[np.float32]) -> NDArray[np.float32]:
        # Creates vector of 1.0 where x > 0 and 0.0 otherwise
        return (x > 0).astype(np.float32)
