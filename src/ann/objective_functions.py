"""
Loss/Objective Functions and Their Derivatives
Implements: Cross-Entropy, Mean Squared Error (MSE)

Convention: inputs are (batch_size, num_classes)
"""
import numpy as np

class MSE():
    """
    Mean Squared Error loss.
    y_true, y_pred : (batch_size, num_classes)  one-hot
    """
    def forward(self, y_true, y_pred):
        self.m = y_true.shape[0]
        loss = 1 / (2 * self.m) * np.sum((y_pred - y_true) ** 2)
        return loss

    def backward(self, y_true, y_pred):
        dZ = (y_pred - y_true) / self.m    # (batch, classes)
        return dZ


class CrossEntropy():
    """
    Softmax + Cross-Entropy loss.
    y_true  : (batch_size, num_classes)  one-hot
    logits  : (batch_size, num_classes)  raw linear output
    """
    def forward(self, y_true, logits):
        self.m = y_true.shape[0]

        # Numerically stable softmax
        logits_stable = logits - np.max(logits, axis=1, keepdims=True)
        exp_scores = np.exp(logits_stable)
        self.probs = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)  # (batch, classes)

        loss = -1 / self.m * np.sum(y_true * np.log(self.probs + 1e-15))
        return loss

    def backward(self, y_true, y_pred):
        dZ = (self.probs - y_true) / self.m    # (batch, classes)
        return dZ

