# DA6401 – Assignment 1: Multi-Layer Perceptron for Image Classification

> **W&B Report:** https://wandb.ai/da25m012-indian-institute-of-technology-madras/dl_assignment/reports/Assgn1--VmlldzoxNjEzMzUzMQ?accessToken=n3xy6tneze465utp50f4qjl9231xkx9i4pqesxnxl2nk34cg29oor2e3npwed1nm
> **GitHub Repository:** https://github.com/da25m012/DL-Assignment-1

---

## Overview
A from-scratch NumPy-only MLP trained on MNIST / Fashion-MNIST.  
No automatic-differentiation libraries (PyTorch, TensorFlow, JAX) are used.

---

## Project Structure
```
.
├── models/
│   └── model.npy
├── notebooks/
│   └── wandb_demo.ipynb
├── README.md
├── requirements.txt
└── src/
    ├── ann/
    │   ├── __init__.py
    │   ├── activations.py         # Sigmoid, Tanh, ReLU, Linear
    │   ├── neural_layer.py        # Single dense layer (forward + backward)
    │   ├── neural_network.py      # Full MLP (forward / backward / train / evaluate)
    │   ├── objective_functions.py # CrossEntropy, MSE
    │   └── optimizers.py          # SGD, Momentum, NAG, RMSProp
    ├── utils/
    │   ├── __init__.py
    │   └── data_loader.py         # Loads & splits MNIST / Fashion-MNIST
    ├── train.py                   # Training entry-point
    ├── inference.py               # Inference entry-point
    ├── best_model.npy             # Best weights saved after training
    └── best_config.json           # Best hyperparameter configuration
```

---

## Installation
```bash
pip install -r requirements.txt
```

---

## Training
Run from the **project root**:
```bash
python src/train.py \
  -d fashion_mnist \
  -e 20 \
  -b 64 \
  -o rmsprop \
  -lr 0.001 \
  -wd 0.0 \
  -nhl 3 \
  -sz 128 \
  -a relu \
  -w_i xavier \
  -l cross_entropy \
  -w_p <your_wandb_project>
```

Add `--no_wandb` to skip W&B logging.

### CLI Arguments
| Flag | Default | Description |
|------|---------|-------------|
| `-d / --dataset` | `fashion_mnist` | `mnist` or `fashion_mnist` |
| `-e / --epochs` | `20` | Training epochs |
| `-b / --batch_size` | `64` | Mini-batch size |
| `-o / --optimizer` | `rmsprop` | `sgd`, `momentum`, `nag`, `rmsprop` |
| `-lr / --learning_rate` | `0.001` | Initial learning rate |
| `-wd / --weight_decay` | `0.0` | L2 regularisation coefficient |
| `-nhl / --num_layers` | `3` | Number of hidden layers |
| `-sz / --hidden_size` | `128` | Neurons per hidden layer (space-separated list) |
| `-a / --activation` | `relu` | `sigmoid`, `tanh`, `relu` |
| `-w_i / --weight_init` | `xavier` | `random` or `xavier` |
| `-l / --loss` | `cross_entropy` | `cross_entropy` or `mean_squared_error` |
| `-w_p / --wandb_project` | `None` | W&B project name |

---

## Inference
```bash
python src/inference.py \
  -d fashion_mnist \
  -nhl 3 \
  -sz 128 \
  -a relu \
  -mp src/best_model.npy
```

Outputs **Accuracy, Precision, Recall, F1-score** on the test set.

---

## Implementation Notes

- **Data layout**: features × batch (column-major), matching the skeleton convention.
- **Output layer**: always uses `Linear` (identity) activation — softmax lives inside the loss.
- **`forward()`** returns raw logits; no softmax is applied externally.
- **`backward()`** returns `(loss, grad_Ws, grad_bs)` where index `0` = last (output) layer.
- **NAG** uses the Bengio et al. single-step reformulation: `v_t = β·v_{t-1} + grad`, `w_t = w - lr·(β·v_t + grad)`.
- Weights are saved as `.npy` dicts; load with `np.load(..., allow_pickle=True).item()`.

