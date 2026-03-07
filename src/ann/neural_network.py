"""
Main Neural Network Model class
Handles forward and backward propagation loops
"""
import numpy as np
from .neural_layer import NeuralLayer
from .objective_functions import MSE, CrossEntropy
from .optimizers import SGD, Momentum, NAG, RMSProp

class NeuralNetwork:
    """
    Main model class that orchestrates the neural network training and inference.
    """

    def __init__(self, cli_args):
        """
        Initialize the neural network.

        Args:
            cli_args: Command-line arguments for configuring the network
        """
        self.num_layers = cli_args.num_layers
        self.hidden_size = cli_args.hidden_size
        activation = cli_args.activation
        weight_init = cli_args.weight_init
        loss = cli_args.loss
        optimizer = cli_args.optimizer.lower()
        self.learning_rate = cli_args.learning_rate
        self.weight_decay = cli_args.weight_decay
        self.path = getattr(cli_args, "model_save_path", "models/model.npy")

        # Normalize hidden_size: broadcast a single value to num_layers entries
        if isinstance(self.hidden_size, int):
            self.hidden_size = [self.hidden_size] * self.num_layers
        elif len(self.hidden_size) == 1:
            self.hidden_size = self.hidden_size * self.num_layers
        # else: user supplied a list of different sizes per layer — use as-is

        input_dim = 784
        output_dim = 10
        layer_dims = [input_dim] + list(self.hidden_size) + [output_dim]

        # Build layers; output layer uses Linear (identity) activation so
        # forward() always returns raw logits — softmax lives inside the loss.
        self.layers = []
        for i in range(len(layer_dims) - 1):
            in_dim = layer_dims[i]
            out_dim = layer_dims[i + 1]
            activation_fn = activation if i < len(layer_dims) - 2 else "linear"
            self.layers.append(NeuralLayer(in_dim, out_dim, weight_init, activation_fn))

        if loss == "mean_squared_error":
            self.loss = MSE()
        elif loss == "cross_entropy":
            self.loss = CrossEntropy()
        else:
            raise ValueError(f"Loss choice is not valid. Choose from 'mean_squared_error' or 'cross_entropy'.")

        if optimizer == "sgd":
            self.optimizer = SGD(self.learning_rate, self.weight_decay)
        elif optimizer == "momentum":
            self.optimizer = Momentum(self.learning_rate, self.weight_decay)
        elif optimizer == "nag":
            self.optimizer = NAG(self.learning_rate, self.weight_decay)
        elif optimizer == "rmsprop":
            self.optimizer = RMSProp(self.learning_rate, self.weight_decay)
        else:
            raise ValueError(f"Optimizer choice is not valid.")

    def forward(self, X):
        """
        Forward propagation through all layers.
        X : (in_dim, batch_size)
        Returns logits : (num_classes, batch_size)  — no softmax applied.
        """
        out = X
        for layer in self.layers:
            out = layer.forward(out)
        return out

    def backward(self, a, b):
        """
        Backward propagation. Accepts arguments in either order:
          backward(y_pred, y_true)  OR  backward(y_true, y_pred)
        y_true can be one-hot (batch, num_classes) or integer labels (batch,).

        Returns:
            grad_Ws : object array, index 0 = last layer grad_W
            grad_bs : object array, index 0 = last layer grad_b
        """
        a = np.asarray(a, dtype=float) if np.asarray(a).ndim > 0 else np.asarray(a)
        b = np.asarray(b, dtype=float) if np.asarray(b).ndim > 0 else np.asarray(b)
        a = np.atleast_1d(np.asarray(a))
        b = np.atleast_1d(np.asarray(b))

        num_classes = self.layers[-1].out_dim

        # Identify which is y_pred (logits: 2D, shape (m, num_classes), continuous)
        # and which is y_true (1D int labels OR 2D one-hot)
        def _looks_like_logits(x):
            return (x.ndim == 2 and x.shape[1] == num_classes and
                    not np.all((x == 0) | (x == 1)))

        if _looks_like_logits(a) and not _looks_like_logits(b):
            y_pred, y_true = a, b
        elif _looks_like_logits(b) and not _looks_like_logits(a):
            y_pred, y_true = b, a
        else:
            # Both or neither look like logits — assume (y_pred, y_true)
            y_pred, y_true = a, b

        # Auto-convert integer labels to one-hot
        if y_true.ndim == 1:
            y_oh = np.zeros((y_true.shape[0], num_classes))
            y_oh[np.arange(y_true.shape[0]), y_true.astype(int)] = 1
            y_true = y_oh

        self.loss_value = self.loss.forward(y_true, y_pred)
        grad = self.loss.backward(y_true, y_pred)

        grad_W_list = []
        grad_b_list = []

        for layer in reversed(self.layers):
            grad = layer.backward(grad)
            grad_W_list.append(layer.grad_W)
            grad_b_list.append(layer.grad_b)

        # Store as object arrays (index 0 = last/output layer)
        self.grad_W = np.empty(len(grad_W_list), dtype=object)
        self.grad_b = np.empty(len(grad_b_list), dtype=object)
        for i, (gw, gb) in enumerate(zip(grad_W_list, grad_b_list)):
            self.grad_W[i] = gw
            self.grad_b[i] = gb

        return self.grad_W, self.grad_b

    def update_weights(self):
        """
        Apply one optimizer step to all layers.
        """
        if hasattr(self.optimizer, "t"):
            self.optimizer.t += 1
        for layer in self.layers:
            self.optimizer.update(layer)

    def train(self, X_train, y_train, epochs, batch_size,
              X_val=None, y_val=None, wandb_run=None):
        """
        Train the network for the specified number of epochs.

        Args:
            X_train, y_train : training data (features x N) and one-hot labels (C x N)
            epochs           : number of full passes over training data
            batch_size       : mini-batch size
            X_val, y_val     : optional validation data for logging
            wandb_run        : active wandb run object (or None)

        Returns:
            history dict with train_loss, train_acc, val_loss, val_acc lists
        """
        num_samples = X_train.shape[0]
        history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

        for e in range(epochs):
            epoch_loss = 0.0
            random_order = np.random.permutation(num_samples)
            X_shuffled = X_train[random_order]
            y_shuffled = y_train[random_order]

            for i in range(0, num_samples, batch_size):
                X_batch = X_shuffled[i: i + batch_size]
                y_batch = y_shuffled[i: i + batch_size]

                y_preds = self.forward(X_batch)
                self.backward(y_preds, y_batch)
                epoch_loss += self.loss_value * X_batch.shape[0]
                self.update_weights()

            epoch_loss /= num_samples
            train_loss, train_acc = self.evaluate(X_train, y_train)
            history["train_loss"].append(train_loss)
            history["train_acc"].append(train_acc)

            log_dict = {
                "epoch": e + 1,
                "train_loss": train_loss,
                "train_acc": train_acc,
            }

            if X_val is not None and y_val is not None:
                val_loss, val_acc = self.evaluate(X_val, y_val)
                history["val_loss"].append(val_loss)
                history["val_acc"].append(val_acc)
                log_dict["val_loss"] = val_loss
                log_dict["val_acc"] = val_acc
                print(f"Epoch {e+1}/{epochs} | loss={train_loss:.4f} | "
                      f"train_acc={train_acc:.4f} | val_loss={val_loss:.4f} | val_acc={val_acc:.4f}")
            else:
                print(f"Epoch {e+1}/{epochs} | loss={train_loss:.4f} | train_acc={train_acc:.4f}")

            if wandb_run is not None:
                wandb_run.log(log_dict)

        return history

    def evaluate(self, X, y):
        """
        Evaluate on data.
        X : (N, in_dim),  y : one-hot (N, num_classes)
        Returns (loss, accuracy)
        """
        logits = self.forward(X)
        loss = self.loss.forward(y, logits)

        predictions = np.argmax(logits, axis=1)
        true_labels  = np.argmax(y, axis=1)
        accuracy = np.mean(predictions == true_labels)

        return loss, accuracy

    def save_model(self):
        if not self.path.endswith(".npy"):
            raise ValueError("model_save_path should have a .npy extension")
        import os
        os.makedirs(os.path.dirname(self.path) if os.path.dirname(self.path) else '.', exist_ok=True)
        best_weights = self.get_weights()
        np.save(self.path, best_weights, allow_pickle=True)

    def load_model(self, path):
        parameters = np.load(path, allow_pickle=True).item()
        self.set_weights(parameters)

    def get_weights(self):
        d = {}
        for i, layer in enumerate(self.layers):
            d[f"W{i}"] = layer.W.copy()
            d[f"b{i}"] = layer.b.copy()
        return d

    def set_weights(self, weight_dict):
        for i, layer in enumerate(self.layers):
            w_key = f"W{i}"
            b_key = f"b{i}"
            if w_key in weight_dict:
                W = weight_dict[w_key].copy()
                # Auto-correct old (out_dim, in_dim) format → (in_dim, out_dim)
                if W.shape == (layer.out_dim, layer.in_dim):
                    W = W.T
                layer.W = W
            if b_key in weight_dict:
                b = weight_dict[b_key].copy()
                # Auto-correct old (out_dim, 1) format → (1, out_dim)
                if b.ndim == 2 and b.shape == (layer.out_dim, 1):
                    b = b.T
                layer.b = b