import numpy as np
from numpy.typing import NDArray

from activations import ActivationFunction


class Layer:
    weights: NDArray[np.float32]
    biases: NDArray[np.float32]

    def __init__(self, input_size: int, output_size: int):
        if input_size < 1:
            raise ValueError("Layer input size must be a positive integer")
        if output_size < 1:
            raise ValueError("Layer output size must be a positive integer")

        # self.__input_size = input_size
        # self.__output_size = output_size

        self.weights = np.random.uniform(
            low=-0.1, high=0.1, size=(output_size, input_size)
        ).astype(np.float32)

        self.biases = np.zeros(output_size).astype(np.float32)

    def feed_forward(self, x: NDArray[np.float32]) -> NDArray[np.float32]:
        if x != self.biases.shape:
            raise ValueError("Input vector must be of shape", self.biases.shape)

        return np.dot(self.weights, x) + self.biases


class NeuralNetwork:
    activation: ActivationFunction
    layers: list[Layer]

    def __init__(
        self,
        activation: ActivationFunction,
        input_size: int,
        output_size: int,
        *hidden_sizes: int,
    ):
        self.activation = activation
        all_sizes = [input_size, *hidden_sizes, output_size]
        self.layers = []

        try:
            for i in range(1, len(all_sizes)):
                self.layers.append(Layer(all_sizes[i - 1], all_sizes[i]))
        except ValueError as e:
            raise ValueError("Error occurred while initializing layers:", e)

    def forward_prop(self, x: NDArray[np.float32]) -> NDArray[np.float32]:
        outputs = x
        for layer in self.layers:
            v_activation = np.vectorize(self.activation.regular)
            outputs = v_activation(layer.feed_forward(outputs))

        return outputs
