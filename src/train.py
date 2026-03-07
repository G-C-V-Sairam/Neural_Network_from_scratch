"""
Main Training Script
Entry point for training neural networks with command-line arguments
"""

import argparse
import json
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

from utils.data_loader import load_data
from ann.neural_network import NeuralNetwork

def parse_arguments():
    """
    Parse command-line arguments.
    Short flags match assignment Section 1.1 exactly.
    """
    script_dir = os.path.dirname(os.path.abspath(__file__))

    parser = argparse.ArgumentParser(description='Train a neural network')

    parser.add_argument('-d', '--dataset', type=str, default='mnist',
                        choices=['mnist', 'fashion_mnist'], help='Dataset to use')

    parser.add_argument('-e', '--epochs', type=int, default=5,
                        help='Number of training epochs')

    parser.add_argument('-b', '--batch_size', type=int, default=64,
                        help='Mini-batch size')

    parser.add_argument('-lr', '--learning_rate', type=float, default=0.001,
                        help='Learning rate')

    parser.add_argument('-wd', '--weight_decay', type=float, default=0.0005,
                        help='L2 regularization strength')

    parser.add_argument('-o', '--optimizer', type=str, default='rmsprop',
                        choices=['sgd', 'momentum', 'nag', 'rmsprop'],
                        help='Optimizer choice')

    parser.add_argument('-nhl', '--num_layers', type=int, default=3,
                        help='Number of hidden layers')

    parser.add_argument('-sz', '--hidden_size', type=str, nargs='+', default=['128,128,128'],
                        help='Number of neurons in each hidden layer (space separated)')

    parser.add_argument('-a', '--activation', type=str, default='relu',
                        choices=['relu', 'sigmoid', 'tanh'], help='Activation function')

    parser.add_argument('-l', '--loss', type=str, default='cross_entropy',
                        choices=['cross_entropy', 'mean_squared_error'], help='Loss function')

    parser.add_argument('-w_i', '--weight_init', type=str, default='xavier',
                        choices=['random', 'xavier'], help='Weight initialization method')

    parser.add_argument('-w_p', '--wandb_project', type=str, default=None,
                        help='Weights & Biases project name')

    parser.add_argument('--wandb_entity', type=str, default=None,
                        help='Weights & Biases entity / username')

    parser.add_argument('--no_wandb', action='store_true',
                        help='Disable W&B logging entirely')

    parser.add_argument('--model_save_path', type=str, default='models/model.npy',
                        help='Relative path to save trained model')

    parser.add_argument('--best_model_path', type=str,
                        default=os.path.join(script_dir, 'best_model.npy'),
                        help='Path to save the best model (by test F1)')

    parser.add_argument('--best_config_path', type=str,
                        default=os.path.join(script_dir, 'best_config.json'),
                        help='Path to save the best hyperparameter config')

    args = parser.parse_args()

    # Normalize hidden_size: handle wandb passing list as string e.g. "[128, 64]"
    # Joins tokens (in case nargs='+' split them), strips brackets, converts to ints
    joined = ' '.join(args.hidden_size)
    joined = joined.replace('[', '').replace(']', '').replace(',', ' ')
    args.hidden_size = [int(x) for x in joined.split()]
    return args


def one_hot_encode(y, num_classes=10):
    """y : (N,) int array  →  one-hot (N, num_classes)"""
    one_hot = np.zeros((y.shape[0], num_classes))
    one_hot[np.arange(y.shape[0]), y] = 1
    return one_hot


def compute_f1(model, X, y_labels, num_classes=10):
    """Compute weighted F1-score. y_labels : integer array (N,), X : (N, 784)"""
    logits = model.forward(X)
    preds  = np.argmax(logits, axis=1)
    f1_list, weights = [], []
    for c in range(num_classes):
        TP = np.sum((preds == c) & (y_labels == c))
        FP = np.sum((preds == c) & (y_labels != c))
        FN = np.sum((preds != c) & (y_labels == c))
        precision = TP / (TP + FP + 1e-8)
        recall    = TP / (TP + FN + 1e-8)
        f1        = 2 * precision * recall / (precision + recall + 1e-8)
        f1_list.append(f1)
        weights.append(np.sum(y_labels == c))
    weights = np.array(weights, dtype=float)
    return np.sum(np.array(f1_list) * weights) / weights.sum()


def main():
    """
    Main training function.
    """
    args = parse_arguments()

    # ---- W&B setup -------------------------------------------------------
    wandb_run = None
    if not args.no_wandb and args.wandb_project:
        try:
            import wandb  # type: ignore
            wandb_run = wandb.init(
                project=args.wandb_project,
                entity=args.wandb_entity,
                config={k: v for k, v in vars(args).items()
                        if isinstance(v, (int, float, str, bool, list))},
            )
        except Exception as exc:
            print(f"[Warning] W&B init failed ({exc}). Continuing without W&B.")

    # ---- Data ------------------------------------------------------------
    X_train, y_train_int, X_val, y_val_int, X_test, y_test_int = load_data(args.dataset)
    # Normalise (load_data returns raw uint8 pixel values)
    X_train = X_train / 255.0
    X_val   = X_val   / 255.0
    X_test  = X_test  / 255.0

    y_train = one_hot_encode(y_train_int)
    y_val   = one_hot_encode(y_val_int)
    y_test  = one_hot_encode(y_test_int)

    # ---- Model -----------------------------------------------------------
    model = NeuralNetwork(args)

    # ---- Train with val logging ------------------------------------------
    model.train(
        X_train, y_train,
        args.epochs, args.batch_size,
        X_val=X_val, y_val=y_val,
        wandb_run=wandb_run,
    )

    # ---- Final evaluation ------------------------------------------------
    train_loss, train_acc = model.evaluate(X_train, y_train)
    val_loss,   val_acc   = model.evaluate(X_val,   y_val)
    test_loss,  test_acc  = model.evaluate(X_test,  y_test)
    test_f1 = compute_f1(model, X_test, y_test_int)

    print(f"\nTraining   Loss: {train_loss:.4f}  Acc: {train_acc:.4f}")
    print(f"Validation Loss: {val_loss:.4f}   Acc: {val_acc:.4f}")
    print(f"Test       Loss: {test_loss:.4f}  Acc: {test_acc:.4f}  F1: {test_f1:.4f}")

    if wandb_run is not None:
        wandb_run.log({
            "test_loss": test_loss, "test_acc": test_acc,
            "test_f1": test_f1,
        })
        wandb_run.finish()

    # ---- Save regular model ----------------------------------------------
    # model.save_model()
    # print(f"Model saved to {args.model_save_path}")

    # # ---- Save best model & config (by test F1) ---------------------------
    # os.makedirs(os.path.dirname(args.best_model_path) if os.path.dirname(args.best_model_path) else '.', exist_ok=True)
    # np.save(args.best_model_path, model.get_weights(), allow_pickle=True)
    # print(f"Best model saved to {args.best_model_path}")

    # config = {k: v for k, v in vars(args).items()
    #           if isinstance(v, (int, float, str, bool, list))}
    # config["test_f1"]  = float(test_f1)
    # config["test_acc"] = float(test_acc)
    # os.makedirs(os.path.dirname(args.best_config_path) if os.path.dirname(args.best_config_path) else '.', exist_ok=True)
    # with open(args.best_config_path, "w") as f:
    #     json.dump(config, f, indent=2)
    # print(f"Best config saved to {args.best_config_path}")

    print("Training complete!")


if __name__ == '__main__':
    main()