"""
Neural Layer Implementation
Handles weight initialization, forward pass, and gradient computation

Convention: X is (batch_size, in_dim), W is (in_dim, out_dim), b is (1, out_dim)
This matches the assignment spec: X shape (b, D_in), output shape (b, D_out).
"""
import numpy as np
from .activations import Sigmoid, Tanh, ReLU, Linear

class NeuralLayer():

    def __init__(self, in_dim, out_dim, weight_init, activation=None):
        """
        Initialise a neural layer of dimensions in_dim x out_dim.
        W : (in_dim, out_dim),  b : (1, out_dim)
        """
        self.in_dim, self.out_dim = in_dim, out_dim
        self.W, self.b = self.weight_initialise(weight_init)

        if activation == "sigmoid":
            self.activation = Sigmoid()
        elif activation == "tanh":
            self.activation = Tanh()
        elif activation == "relu":
            self.activation = ReLU()
        elif activation == "linear" or activation is None:
            self.activation = Linear()
        else:
            raise ValueError(f"Unsupported Activation Function: {activation}. Choose from 'sigmoid', 'tanh' or 'relu'.")

    def weight_initialise(self, weight_init):
        """
        Initialise weights for the layer based on parsed input.
        W shape: (in_dim, out_dim)
        b shape: (1, out_dim)
        """
        if weight_init == "random":
            W = np.random.randn(self.in_dim, self.out_dim) * 0.1
            b = np.zeros((1, self.out_dim))

        elif weight_init == "xavier":
            std = np.sqrt(2 / (self.in_dim + self.out_dim))
            W = np.random.normal(loc=0.0, scale=std, size=(self.in_dim, self.out_dim))
            b = np.zeros((1, self.out_dim))

        else:
            raise ValueError(f"Unsupported Weight Initialisation type: {weight_init}. Choose from 'random' or 'xavier'.")

        return W, b

    def forward(self, X):
        """
        Compute one forward pass through the layer.
        X : (batch_size, in_dim)
        Returns A : (batch_size, out_dim)
        """
        self.X = X
        self.Z = X @ self.W + self.b          # (batch, out_dim)
        self.A = self.activation.forward(self.Z)
        return self.A

    def backward(self, dA):
        """
        Compute one backward pass through the layer.
        dA : (batch_size, out_dim)  — gradient w.r.t. this layer's output,
             already scaled by 1/m from the loss function.
        Returns dX : (batch_size, in_dim)
        Also stores self.grad_W (in_dim, out_dim) and self.grad_b (1, out_dim).
        """
        dZ = dA * self.activation.backward(self.Z, self.A)  # (batch, out_dim)

        self.grad_W = self.X.T @ dZ          # (in_dim, out_dim)
        self.grad_b = np.sum(dZ, axis=0, keepdims=True)  # (1, out_dim)

        dX = dZ @ self.W.T                   # (batch, in_dim)
        return dX

