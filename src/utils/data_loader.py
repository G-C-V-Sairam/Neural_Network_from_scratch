"""
Data Loading and Preprocessing
Handles MNIST and Fashion-MNIST datasets
"""

import numpy as np
from keras.datasets import mnist, fashion_mnist


def load_data(dataset_name, validation_split=0.1):

    if dataset_name == "mnist":
        (X_train, y_train), (X_test, y_test) = mnist.load_data()

    elif dataset_name == "fashion_mnist":
        (X_train, y_train), (X_test, y_test) = fashion_mnist.load_data()

    else:
        raise ValueError("Dataset must be 'mnist' or 'fashion_mnist'.")

    X_train = X_train.astype(np.float32).reshape(X_train.shape[0], -1)
    X_test = X_test.astype(np.float32).reshape(X_test.shape[0], -1)

    num_train = X_train.shape[0]
    val_size = int(validation_split * num_train)

    X_val = X_train[:val_size]
    y_val = y_train[:val_size]

    X_train = X_train[val_size:]
    y_train = y_train[val_size:]

    return X_train, y_train, X_val, y_val, X_test, y_test