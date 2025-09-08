import numpy as np

from activations import ActivationFunction
from costs import CostFunction


class Layer:
    weights: np.ndarray
    biases: np.ndarray

    def __init__(self, input_size: int, output_size: int):
        if input_size < 1:
            raise ValueError("Layer input size must be a positive integer")
        if output_size < 1:
            raise ValueError("Layer output size must be a positive integer")

        self.weights = (
            np.random.normal(size=(output_size, input_size)).astype(np.float32) * 0.01
        )
        self.biases = np.zeros((output_size, 1), dtype=np.float32)

    def feed_forward(self, x: np.ndarray) -> np.ndarray:
        if x.shape[0] != self.weights.shape[1]:
            raise ValueError(
                f"Expected input of shape ({self.weights.shape[1]},), got {x.shape}"
            )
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

    def forward_prop(self, x: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray]]:
        activations = [x]
        pre_activations: list[np.ndarray] = []
        for layer in self.layers:
            pre = layer.feed_forward(activations[-1])  # z = Wx + b (pre-activation)
            act = self.activation.regular(pre)  # a = activation(z)
            pre_activations.append(pre)
            activations.append(act)
        # Return both activated and non-activated outputs so backprop can use them later
        return activations, pre_activations

    def back_prop(self, x: np.ndarray, expected: np.ndarray, cost: CostFunction):
        activations, pre_activations = self.forward_prop(x)

        # Storage for weight and bias gradients
        w_grads = [np.zeros_like(layer.weights) for layer in self.layers]
        b_grads = [np.zeros_like(layer.biases) for layer in self.layers]

        # Output error
        delta = cost.derivative(
            expected.reshape(-1, 1),  # reshape because I have trust issues
            activations[-1],
        ) * self.activation.derivative(pre_activations[-1])

        w_grads[-1] = np.dot(delta, activations[-2].T)
        b_grads[-1] = delta

        for l_i in range(2, len(self.layers) + 1):
            pre_activation = pre_activations[-l_i]
            sp = self.activation.derivative(pre_activation)
            delta = np.dot(self.layers[-l_i + 1].weights.T, delta) * sp

            w_grads[-l_i] = np.dot(delta, activations[-l_i - 1].T)
            b_grads[-l_i] = delta

        return w_grads, b_grads

    def update_params(
        self,
        w_grads: list[np.ndarray],
        b_grads: list[np.ndarray],
        learn_rate: float,
    ):
        for i, layer in enumerate(self.layers):
            layer.weights -= learn_rate * w_grads[i]
            layer.biases -= learn_rate * b_grads[i]

    def train(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        cost: CostFunction,
        learn_rate: float = 0.1,
        epochs: int = 1000,
    ):
        losses: list[float] = []
        for epoch in range(epochs):
            total_loss = 0.0

            for x, y in zip(X, Y):
                x_reshaped = x.reshape(-1, 1)
                w_grads, b_grads = self.back_prop(x_reshaped, y, cost)
                self.update_params(w_grads, b_grads, learn_rate)
                predicted, _ = self.forward_prop(x_reshaped)
                total_loss += cost.regular(predicted[-1], y.reshape(-1, 1))

            avg_loss = total_loss / len(X)
            losses.append(avg_loss)

            if epoch % 100 == 0:
                print(f"Epoch {epoch}, Loss: {avg_loss:.4f}")

        return losses

    def predict(self, x: np.ndarray) -> np.ndarray:
        activations, _ = self.forward_prop(x.reshape(-1, 1))
        return activations[-1]
