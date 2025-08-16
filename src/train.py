# Copyright (c) 2025 Roozmehr Jalilian
# SPDX-License-Identifier: Apache-2.0
# Main ML training script

# Module imports
from time import time
import copy
import numpy as np
from scipy import stats
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from tqdm import tqdm
import optuna
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.metrics import r2_score
import sys
import os
from utils import *

# Typing imports
from typing import Dict, Tuple
from numpy.typing import ArrayLike
from optuna.trial import Trial
from torch import Tensor
from torch.optim import Optimizer
from torch.utils.data import Dataset, DataLoader, TensorDataset

################################################################################
### User-defined parameters
################################################################################
# Check if GPU is available
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Target standard cell
# TODO: Set this from command line
STD_CELL = "NAND2"

# ML model parameters
INPUT_DIM = 5

# Dataset uniformization parameters
NUM_BINS = 80
NUM_SAMPLES_PER_BIN = 2000

# Training parameters
VAL_PERCENTAGE = 0.2
BATCH_SIZE = 8192
MODEL_MODE = "mse"
NUM_EPOCHS_MAX = 100

# Random seeds
USE_RANDOM_SEED = True
RANDOM_SEED = 42

# Other parameters
INF = 1e9


################################################################################
### ML model architecture
################################################################################
class DropoutFCLayer(nn.Module):
    def __init__(
        self, input_dim: int, embed_dim: int, activation_func: str, p_dropout: float
    ):
        super(DropoutFCLayer, self).__init__()
        self.fc = nn.Linear(input_dim, embed_dim)
        self.norm = nn.BatchNorm1d(embed_dim)
        match activation_func:
            case "ReLU":
                self.activation = nn.ReLU()
            case "GELU":
                self.activation = nn.GELU()
            case "ELU":
                self.activation = nn.ELU()
            case _:
                self.activation = nn.ReLU()
        self.drop = nn.Dropout(p=p_dropout)

    def forward(self, x: Tensor) -> Tensor:
        out = x
        out = self.fc(out)
        out = self.norm(out)
        out = self.activation(out)
        out = self.drop(out)
        return out


class MonteCarloDropoutMLP(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dims: list[int],
        dropouts: list[float],
        activation_func: str = "GELU",
        mode: str = "mse",
    ):
        super(MonteCarloDropoutMLP, self).__init__()
        self.mode = mode
        self.hidden_layers = []

        # Hidden layers
        assert len(hidden_dims) > 0
        self.hidden_layers.append(
            DropoutFCLayer(input_dim, hidden_dims[0], activation_func, dropouts[0])
        )
        if len(hidden_dims) > 1:
            for i in range(1, len(hidden_dims)):
                self.hidden_layers.append(
                    DropoutFCLayer(
                        hidden_dims[i - 1], hidden_dims[i], activation_func, dropouts[i]
                    )
                )

        # Convert to nn.Sequential
        self.hidden_layers = nn.Sequential(*self.hidden_layers)

        # Output layer(s)
        self.mean_layer = nn.Linear(hidden_dims[-1], 1)
        if self.mode == "heteroscedastic":
            self.var_layer = nn.Linear(hidden_dims[-1], 1)

    def forward(self, x: Tensor) -> Tensor | Tuple[Tensor, Tensor]:
        out = x
        for hidden_layer in self.hidden_layers:
            out = hidden_layer(out)

        mean = self.mean_layer(out)
        if self.mode == "heteroscedastic":
            log_var = self.var_layer(out)
            return mean, log_var

        return mean


################################################################################
### Wrapper functions for Optuna
################################################################################
def define_model(trial: Trial) -> nn.Module:
    """Defines the ML model for Optuna."""
    n_layers = trial.suggest_int("n_layers", 1, 10)
    activation_func = trial.suggest_categorical(
        "activation_func", ["ReLU", "ELU", "GELU"]
    )

    hidden_dims = []
    dropouts = []
    for i in range(n_layers):
        hidden_dims.append(trial.suggest_int(f"n_units_l{i}", 4, 1024))
        dropouts.append(trial.suggest_float(f"dropout_l{i}", 0.2, 0.5))

    model = MonteCarloDropoutMLP(
        input_dim=INPUT_DIM,
        hidden_dims=hidden_dims,
        dropouts=dropouts,
        activation_func=activation_func,
        mode="mse",
    )
    model.to(DEVICE)

    return model


# TODO: Either modify the current train & eval function, or write a new one
# specific for XGBoost models


def train_eval_model(
    model: nn.Module,
    optimizer: Optimizer,
    train_loader: DataLoader,
    val_loader: DataLoader,
) -> float:
    """Defines the model training and evaluation procedures for Optuna."""
    # Initializations
    loss_check_period = 10
    loss_check_threshold = 0.1
    loss_check_counter = 1
    best_loss_so_far = INF
    val_loss = 0
    reached_optimum = False

    # Set mixed-precision scaler and learning rate scheduler
    scaler = torch.amp.GradScaler(DEVICE)
    scheduler = ReduceLROnPlateau(
        optimizer=optimizer,
        mode="min",
        factor=0.5,
        patience=loss_check_period,
        threshold=loss_check_threshold,
        threshold_mode="rel",
    )

    for epoch in range(NUM_EPOCHS_MAX):
        # End training if reached optimal point
        if reached_optimum:
            break

        # Training loop
        model.train()
        for i, (x_batch, y_batch) in enumerate(train_loader):
            # Reset gradients
            optimizer.zero_grad()

            with torch.amp.autocast(device_type=DEVICE, dtype=torch.float16):
                # Get model prediction
                pred = model(x_batch)

                # Loss calculation
                if model.mode == "mse":
                    y_pred = pred.view(-1)
                    loss = mse_loss(y_pred=y_pred, y_true=y_batch)
                elif model.mode == "heteroscedastic":
                    y_pred_mean, y_pred_var = pred[0].view(-1), pred[1].view(-1)
                    loss = heteroscedastic_loss(
                        mean=y_pred_mean, log_var=y_pred_var, y_true=y_batch
                    )

                # Backpropagation & mixed-precision stuff
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

        # Validation loop
        model.eval()
        running_loss = []
        for i, (x_batch, y_batch) in enumerate(val_loader):
            # Get current batch size
            batch_size_val = y_batch.shape[0]

            with torch.no_grad():
                # Get model prediction
                pred = model(x_batch)

                # Loss calculation
                if model.mode == "mse":
                    y_pred = pred.view(-1)
                    loss = mse_loss(y_pred=y_pred, y_true=y_batch)
                elif model.mode == "heteroscedastic":
                    y_pred_mean, y_pred_var = pred[0].view(-1), pred[1].view(-1)
                    loss = heteroscedastic_loss(
                        mean=y_pred_mean, log_var=y_pred_var, y_true=y_batch
                    )

                # Record average loss per sample
                avg_sample_loss = loss.item() / batch_size_val
                running_loss.append(avg_sample_loss)

        # Record average loss per epoch
        val_loss = np.mean(running_loss)

        # Step learning rate scheduler
        scheduler.step(val_loss)

        # Check if we've reached local optimum
        loss_check_counter += 1
        rel_diff = (best_loss_so_far - val_loss) / best_loss_so_far
        if rel_diff >= loss_check_threshold:  # found a better optima
            best_loss_so_far = val_loss  # this is the best loss yet
            loss_check_counter = 1  # reset loss check counter
        if loss_check_counter >= loss_check_period * 2:
            reached_optimum = True

    return val_loss


def objective(trial: Trial) -> float:
    """Objective function for Optuna."""
    uniformize_data = trial.suggest_categorical("uniformize_data", [True, False])

    # Load dataset
    # TODO: Make it so that the dataset is generated & pre-processed in another function
    train_dataset = PropagationDelayDataset(
        csv_file=f"{ROOT_DIR}/{TRAIN_DATASET_DIR}/{STD_CELL}-node-45_tt-TRAIN-pvar-0.1.csv",
        trimmed_size=0.5,
        remove_outliers=False,
    )

    # Make dataset more uniform (if specified)
    if uniformize_data:
        train_dataset.uniformize(num_bins=NUM_BINS, samples_per_bin=NUM_SAMPLES_PER_BIN)

    # Initialize dataset tensors
    train_dataset.init_tensors(move_to_gpu=False)
    X, y = train_dataset.X, train_dataset.y

    # Split dataset into train & validation segments
    X_train, y_train, X_val, y_val = split_train_test(X, y, VAL_PERCENTAGE, RANDOM_SEED)

    # TODO: Call all the other functions here, and return an accuracy metric as
    # the objective function's output


################################################################################
### Main program
################################################################################
def main(argv):
    # Random seed initializations (used for debugging and replication purposes)
    if not USE_RANDOM_SEED:
        torch.manual_seed(RANDOM_SEED)
        np.random.seed(RANDOM_SEED)

    # TODO: Decode given commandline arguments and pass them to target functions


################################################################################
### Running the program from command line
################################################################################
if __name__ == "__main__":
    main(sys.argv[1:])
