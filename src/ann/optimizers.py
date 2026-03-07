"""
Optimization Algorithms
Implements: SGD, Momentum, Adam, Nadam, etc.
"""
import numpy as np

class SGD:
    def __init__(self, learning_rate, weight_decay):
        self.lr = learning_rate
        self.wd = weight_decay

    def update(self,layer):
        layer.W = (1 - self.lr * self.wd) * layer.W - self.lr * layer.grad_W
        layer.b = layer.b - self.lr * layer.grad_b

class Momentum:
    def __init__(self, learning_rate, weight_decay, beta=0.9):
        self.lr = learning_rate
        self.wd = weight_decay
        self.beta = beta
        self.velocity_W = {}
        self.velocity_b = {}

    def update(self, layer):
        if layer not in self.velocity_W:
            self.velocity_W[layer] = np.zeros_like(layer.W)
            self.velocity_b[layer] = np.zeros_like(layer.b)

        self.velocity_W[layer] = (self.beta * self.velocity_W[layer] + layer.grad_W)
        self.velocity_b[layer] = (self.beta * self.velocity_b[layer] + layer.grad_b)

        layer.W = (1 - self.lr * self.wd) * layer.W - self.lr * self.velocity_W[layer]
        layer.b -= self.lr * self.velocity_b[layer]

class NAG:
    def __init__(self, learning_rate, weight_decay, beta=0.9):
        self.lr = learning_rate
        self.wd = weight_decay
        self.beta = beta
        self.velocity_W = {}
        self.velocity_b = {}

    def update(self, layer):
        if layer not in self.velocity_W:
            self.velocity_W[layer] = np.zeros_like(layer.W)
            self.velocity_b[layer] = np.zeros_like(layer.b)

        v_prev_W = self.velocity_W[layer]
        v_prev_b = self.velocity_b[layer]

        # Update velocity
        self.velocity_W[layer] = (self.beta * self.velocity_W[layer] + layer.grad_W)
        self.velocity_b[layer] = (self.beta * self.velocity_b[layer] + layer.grad_b)

        # Nesterov update
        layer.W = (1 - self.lr * self.wd) * layer.W - self.lr * (self.beta * self.velocity_W[layer] + layer.grad_W)
        layer.b -= self.lr * (self.beta * self.velocity_b[layer] + layer.grad_b)

class RMSProp:
    def __init__(self, learning_rate, weight_decay, beta=0.9, epsilon=1e-8):
        self.lr = learning_rate
        self.wd = weight_decay
        self.beta = beta
        self.epsilon = epsilon
        self.s_W = {}
        self.s_b = {}

    def update(self, layer):
        if layer not in self.s_W:
            self.s_W[layer] = np.zeros_like(layer.W)
            self.s_b[layer] = np.zeros_like(layer.b)

        self.s_W[layer] = (self.beta * self.s_W[layer] + (1 - self.beta) * (layer.grad_W ** 2))
        self.s_b[layer] = (self.beta * self.s_b[layer] + (1 - self.beta) * (layer.grad_b ** 2))

        layer.W = (1 - self.lr * self.wd) * layer.W - self.lr * (layer.grad_W / (np.sqrt(self.s_W[layer]) + self.epsilon))
        layer.b -= self.lr * (layer.grad_b / (np.sqrt(self.s_b[layer]) + self.epsilon))





        

        