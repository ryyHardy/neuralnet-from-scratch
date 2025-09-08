import matplotlib.pyplot as plt
import numpy as np

from activations import Sigmoid
from costs import MSE
from network import NeuralNetwork


def main():
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float32)

    Y = np.array([[0], [1], [1], [0]], dtype=np.float32)

    nn = NeuralNetwork(Sigmoid(), 2, 1, 2)
    cost_fn = MSE()

    losses = nn.train(X, Y, cost_fn, learn_rate=1, epochs=10000)

    # See predictions
    for x, y in zip(X, Y):
        pred = nn.predict(x)
        print(f"Input: {x}, Target: {y}, Prediction: {pred.round(4)}")

    # Plot loss curve
    plt.plot(losses)
    plt.show()

    print("Hello from neuralnet-from-scratch!")


if __name__ == "__main__":
    main()
