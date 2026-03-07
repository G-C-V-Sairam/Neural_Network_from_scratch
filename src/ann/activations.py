"""
Activation Functions and Their Derivatives
Implements: ReLU, Sigmoid, Tanh, Softmax
"""

import numpy as np

"""
Forward:
Input : Z of shape (out_dim, batch_size)
Returns: A of same shape

Backward:
Input : Z for ReLU, A for Sigmoid and Tanh
Returns : derivative dZ/dA element-wise
"""

class Sigmoid:
    def forward(self, Z):
        # For Stability incase of Z achieving very large negative values
        A = np.zeros_like(Z)
        pos = Z >= 0
        neg = Z < 0

        A[pos] = 1 / (1 + np.exp(-Z[pos]))
        exp_z = np.exp(Z[neg])
        A[neg] = exp_z / (1 + exp_z)

        return A

    def backward(self, Z, A):
        return A * (1 - A)


class Tanh:
    def forward(self, Z):
        return np.tanh(Z)

    def backward(self, Z, A):
        return (1 - A ** 2)


class ReLU:
    def forward(self, Z):
        return np.maximum(Z, 0)

    def backward(self, Z, A):
        return (Z > 0).astype(float)


class Linear:
    """Identity activation — used for the output layer (returns raw logits)."""

    def forward(self, Z):
        return Z

    def backward(self, Z, A):
        return np.ones_like(Z)

