"""
Inference Script
Evaluate trained models on test sets
"""

import argparse
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

from ann.neural_network import NeuralNetwork
from utils.data_loader import load_data

def load_best_config():
    """
    Load best hyperparameter config from JSON.
    Looks for best_config.json in the same directory as this script (src/).
    Falls back gracefully if file is missing.
    """
    import json
    # Always resolve relative to this script's directory, not CWD
    script_dir = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(script_dir, 'best_config.json')
    if os.path.exists(config_path):
        with open(config_path) as f:
            return json.load(f)
    return {}


def parse_arguments():
    """
    Parse command-line arguments for inference.
    CLI is identical to train.py per assignment spec (Section 1.2).
    Defaults are loaded from best_config.json so inference always matches
    the saved model's architecture, regardless of what was trained.
    """
    # Load saved config first — use it to set intelligent defaults
    saved = load_best_config()

    parser = argparse.ArgumentParser(description='Run inference on test set')

    # Default model path: best_model.npy in the same directory as this script
    script_dir = os.path.dirname(os.path.abspath(__file__))
    default_model_path = os.path.join(script_dir, 'best_model.npy')

    parser.add_argument('-mp', '--model_path', type=str, default=default_model_path,
                        help='Relative path to saved model weights (.npy)')

    parser.add_argument('-d', '--dataset', type=str, choices=['mnist', 'fashion_mnist'],
                        default=saved.get('dataset', 'fashion_mnist'),
                        help='Dataset to evaluate on')

    parser.add_argument('-b', '--batch_size', type=int, default=saved.get('batch_size', 64),
                        help='Batch size for inference')

    parser.add_argument('-e', '--epochs', type=int, default=saved.get('epochs', 20),
                        help='Number of training epochs (unused in inference, kept for CLI parity)')

    parser.add_argument('-nhl', '--num_layers', type=int,
                        default=saved.get('num_layers', 3),
                        help='Number of hidden layers')

    parser.add_argument('-sz', '--hidden_size', type=int, nargs='+',
                        default=saved.get('hidden_size', [128]),
                        help='Number of neurons in each hidden layer')

    parser.add_argument('-a', '--activation', type=str, choices=['relu', 'sigmoid', 'tanh'],
                        default=saved.get('activation', 'relu'),
                        help='Activation function for hidden layers')

    parser.add_argument('-w_i', '--weight_init', type=str, choices=['random', 'xavier'],
                        default=saved.get('weight_init', 'xavier'),
                        help='Weight initialization method')

    parser.add_argument('-l', '--loss', type=str, choices=['cross_entropy', 'mean_squared_error'],
                        default=saved.get('loss', 'cross_entropy'),
                        help='Loss function')

    parser.add_argument('-o', '--optimizer', type=str,
                        choices=['sgd', 'momentum', 'nag', 'rmsprop'],
                        default=saved.get('optimizer', 'rmsprop'),
                        help='Optimizer')

    parser.add_argument('-lr', '--learning_rate', type=float,
                        default=saved.get('learning_rate', 0.001),
                        help='Learning rate')

    parser.add_argument('-wd', '--weight_decay', type=float,
                        default=saved.get('weight_decay', 0.0),
                        help='L2 regularization strength')

    parser.add_argument('-w_p', '--wandb_project', type=str, default=None,
                        help='Weights & Biases project name')

    return parser.parse_args()


def load_model(model_path):
    """
    Load trained model from disk.
    """
    if not model_path.endswith(".npy"):
        raise ValueError("Model file must be a .npy file")

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")

    data = np.load(model_path, allow_pickle=True).item()
    return data


def evaluate_model(model, X_test, y_test):
    """
    Evaluate model on test data.
    X_test  : (N, 784)
    y_test  : (N,) integer labels
    Returns dict with logits, loss, accuracy, f1, precision, recall.
    """
    logits = model.forward(X_test)   # (N, num_classes)

    num_classes = 10
    y_one_hot = np.zeros((y_test.shape[0], num_classes))
    y_one_hot[np.arange(y_test.shape[0]), y_test] = 1

    loss = model.loss.forward(y_one_hot, logits)

    preds    = np.argmax(logits, axis=1)
    accuracy = np.mean(preds == y_test)

    precision_list, recall_list, f1_list = [], [], []
    for c in range(num_classes):
        TP = np.sum((preds == c) & (y_test == c))
        FP = np.sum((preds == c) & (y_test != c))
        FN = np.sum((preds != c) & (y_test == c))

        precision = TP / (TP + FP + 1e-8)
        recall    = TP / (TP + FN + 1e-8)
        f1        = 2 * precision * recall / (precision + recall + 1e-8)

        precision_list.append(precision)
        recall_list.append(recall)
        f1_list.append(f1)

    return {
        "logits":    logits,
        "loss":      loss,
        "accuracy":  accuracy,
        "precision": np.mean(precision_list),
        "recall":    np.mean(recall_list),
        "f1":        np.mean(f1_list),
    }


def main():
    """
    Main inference function.
    Returns Dictionary - logits, loss, accuracy, f1, precision, recall
    """
    args = parse_arguments()

    model = NeuralNetwork(args)
    weights = load_model(args.model_path)
    model.set_weights(weights)

    _, _, _, _, X_test, y_test = load_data(args.dataset)
    X_test /= 255.0

    results = evaluate_model(model, X_test, y_test)
    print(f"Loss: {results['loss']:.4f}")
    print(f"Accuracy: {results['accuracy']:.4f}")
    print(f"Precision: {results['precision']:.4f}")
    print(f"Recall: {results['recall']:.4f}")
    print(f"F1-score: {results['f1']:.4f}")
    print("Evaluation complete!")

    return results


if __name__ == '__main__':
    main()