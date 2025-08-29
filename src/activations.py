from abc import ABC, abstractmethod
from math import e


class ActivationFunction(ABC):
    @abstractmethod
    def regular(self, x: float) -> float:
        pass

    @abstractmethod
    def derivative(self, x: float) -> float:
        pass


class Sigmoid(ActivationFunction):
    def regular(self, x: float) -> float:
        return 1 / (1 + e ** (-x))

    def derivative(self, x: float) -> float:
        return self.regular(x) * (1 - self.regular(x))


class ReLU(ActivationFunction):
    def regular(self, x: float) -> float:
        return max(0, x)

    def derivative(self, x: float) -> float:
        return 1 if x > 0 else 0
