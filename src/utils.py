# Copyright (c) 2025 Roozmehr Jalilian
# SPDX-License-Identifier: Apache-2.0
# Utility functions & classes
import math
import numpy as np
from numpy.typing import ArrayLike
import pandas as pd
from pandas import DataFrame
import seaborn as sns
import matplotlib.pyplot as plt
from typing import Dict, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import Dataset
from pandas import Timedelta

################################################################################
### Directory paths
################################################################################
ROOT_DIR = "/Users/roozmehr/Projects/CML4REL"
TRAIN_DATASET_DIR = "data/processed/train"
TEST_DATASET_DIR = "data/processed/test"
MODEL_DIR = "models"
PLOT_DIR = "plots"


################################################################################
### Utility functions
################################################################################
def calc_var(base_val: float, p_var: float) -> float:
    """
    Calculates the standard deviation for a normal random variable based on relative variation percentage.

    Parameters
    ----------
    base_val : float
        Base value
    p_var : float
        Variation percentage equivalent to 3-sigma deviation

    Returns
    -------
    float
        Equivalent standard deviation
    """
    # 3 * sigma = p_var * base_val
    sigma = abs(p_var * base_val / 3)
    if sigma == 0:  # put just in case Gerabaldi throws an error for zero deviation
        sigma = 1e-5

    return sigma


def days_to_years(v: Timedelta) -> int:
    return v.days // 360


def dict_to_device(orig: Dict[str, Tensor], device: str):
    new = {}
    for k, v in orig.items():
        if isinstance(v, Tensor):
            new[k] = v.to(device)
        elif isinstance(v, list):
            new[k] = [item.to(device) for item in v if isinstance(item, Tensor)]
        else:
            new[k] = (
                v  # If it's neither a tensor nor a list of tensors, leave it unchanged
            )
    return new


def mse_loss(y_pred: Tensor, y_true: Tensor) -> Tensor:
    mse = F.mse_loss(y_pred, y_true)
    return mse

def log_cosh_loss(y_pred: Tensor, y_true: Tensor) -> Tensor:
    def _log_cosh(x: Tensor) -> Tensor:
        return x + F.softplus(-2. * x) - math.log(2.0)
    return torch.mean(_log_cosh(y_pred - y_true))

def heteroscedastic_loss(mean: Tensor, log_var: Tensor, y_true: Tensor) -> Tensor:
    precision = torch.exp(-log_var)
    mse = torch.mean(0.5 * precision * (y_true - mean) ** 2 + log_var)
    return mse


def init_weights(module: nn.Module):
    if isinstance(module, nn.Linear):
        nn.init.xavier_uniform_(module.weight)
        # if module.bias is not None:
            # nn.init.constant_(module.bias, 0)
        module.bias.data.fill_(1e-2)


def split_train_test(
    features: Tensor, labels: Tensor, test_size: float, rand_state: int = 42
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """Splits two tensors with the same length into train and test segments."""
    # Generate random masks
    rand_mask = torch.rand(features.shape[0])
    train_mask = rand_mask >= test_size
    test_mask = rand_mask < test_size

    # Split based on obtained masks
    features_train, labels_train = torch.masked_select(
        features, train_mask.unsqueeze(-1).expand(-1, features.shape[1])
    ), torch.masked_select(labels, train_mask)
    features_test, labels_test = torch.masked_select(
        features, test_mask.unsqueeze(-1).expand(-1, features.shape[1])
    ), torch.masked_select(labels, test_mask)

    # Unflatten feature matrices
    features_train = features_train.unflatten(0, (-1, features.shape[1]))
    features_test = features_test.unflatten(0, (-1, features.shape[1]))

    return features_train, labels_train, features_test, labels_test


################################################################################
### Utility classes
################################################################################
class PropagationDelayDataset(Dataset):
    """
    Custom `Dataset` object for storing the propagation delay dataset values.
    """

    def __init__(
        self,
        csv_file: str,
        trimmed_size: float = 1.0,
        remove_outliers: bool = True,
        normalize=False,
        uniformize=False,
        scale_target=False,
    ):
        # Initializations
        self.feature_labels = [  # order is important
            "load capacitance",
            "input signal probability",
            "stress to idle vdd ratio",
            "stress temperature",
            "average w_l ratio",
            "stress time",
        ]
        self.target_label = "propagation delay diff"
        self.num_devices = 0
        self.unique_values = {}
        self.feature2index_map = {}
        self.index2feature_map = {}
        self.stats = {
            "mean": {},
            "std": {},
            "max": {},
            "min": {},
        }
        self.X: Tensor
        self.y: Tensor

        # Read data from .csv file
        self.df_raw = pd.read_csv(csv_file)

        # Store unique values of the dataset features
        self.num_devices = self.df_raw.nunique()["device id"]
        for l in self.feature_labels:
            self.unique_values[l] = list(self.df_raw[l].unique())

        # Construct a one-to-one mapping from feature labels to index numbers
        for i in range(len(self.feature_labels)):
            self.feature2index_map[self.feature_labels[i]] = i
            self.index2feature_map[i] = self.feature_labels[i]

        # Make a copy of the raw dataframe & process it
        self.df = self.df_raw.copy()
        self.df["load capacitance"] = self.df["load capacitance"].apply(
            lambda x: np.log10(1e15 * x)
        )  # scaling from F to fF and taking the log

        # Scale target label if applicable
        if scale_target:
            self.df[self.target_label] = self.df[self.target_label].apply(np.log1p)
            self.df = self.df.fillna(0)

        # Trim dataset if specified
        if trimmed_size < 1.0:
            n_dev_omit = self.num_devices - round(self.num_devices * trimmed_size)
            self.df = self.df[self.df["device id"] >= n_dev_omit]

        # Remove bad samples from dataset
        self.df = self.df[self.df[self.target_label] >= 0]

        # Remove outliers if specified
        if remove_outliers:
            # q_low = self.df["propagation delay diff"].quantile(0.01)
            q_hi = self.df[self.target_label].quantile(0.99)
            self.df = self.df[
                (self.df[self.target_label] < q_hi)
                # & (self.df["propagation delay diff"] > q_low)
            ]

        # Drop columns that aren't needed
        self.df = self.df.drop(
            columns=[
                "device id",
                "n_1 threshold voltage diff",
                "p_1 threshold voltage diff",
            ]
        )

        # Re-order the dataframe columns
        self.cols_ordered = [self.target_label] + self.feature_labels
        self.df = self.df[self.cols_ordered]

        # Get statistics of each column (used for normalizing)
        self.update_statistics()

    def update_statistics(self):
        """Calculates and updates statistics for each column in the main dataframe."""
        for col in self.df.columns:
            self.stats["mean"][col] = self.df[col].mean()
            self.stats["std"][col] = self.df[col].std()
            self.stats["max"][col] = self.df[col].max()
            self.stats["min"][col] = self.df[col].min()

    def uniformize(self, num_bins: int = 50, samples_per_bin: int = 1000):
        """Makes the target label distribution as uniform as possible."""
        # Re-transform the target label from log to scalar
        # self.df["propagation delay diff"] = self.df["propagation delay diff"].apply(
        #     np.expm1
        # )

        # Divide the dataframe into equal-width bins
        self.df["bin_number"] = pd.cut(
            self.df[self.target_label], bins=num_bins, labels=False
        )

        # Sample uniformly from each bin
        self.df = self.df.groupby("bin_number").apply(
            lambda x: x.sample(n=samples_per_bin, replace=True)
        )

        # Drop the bin number column
        self.df = self.df.drop(columns=["bin_number"])

        # Reset dataframe index
        self.df = self.df.reset_index(drop=True)

        # # Transform the target label from scalar to log
        # self.df["propagation delay diff"] = self.df["propagation delay diff"].apply(
        #     np.log1p
        # )

        # Re-calculate dataset statistics
        self.update_statistics()

    def normalize(
        self,
        means: Dict[str, float] | None = None,
        stds: Dict[str, float] | None = None,
    ):
        if (means is None) or (stds is None):
            for col in self.df.columns:
                self.df[col] = (self.df[col] - self.stats["mean"][col]) / self.stats[
                    "std"
                ][col]
        else:
            for col in means.keys:
                self.df[col] = (self.df[col] - means[col]) / stds[col]

        # Re-calculate dataset statistics
        self.update_statistics()

    def get_sample(
        self,
        dev_id: int | None = None,
        op_conds: Dict[str, float] | None = None,
        normalize: bool = False,
        norm_means: Dict[str, float] | None = None,
        norm_stds: Dict[str, float] | None = None,
        plot: bool = False,
        ret_tensor: bool = True,
    ) -> Tuple[int, Dict[str, float], Tuple[Tensor, Tensor] | DataFrame]:
        feature_list = [
            "load capacitance",
            "stress temperature",
            "input signal probability",
            "stress to idle vdd ratio",
        ]
        if dev_id is None:
            dev_id = np.random.randint(0, self.num_devices)

        if op_conds is None:
            op_conds = {}

        for feature in feature_list:
            if feature not in op_conds.keys():
                op_conds[feature] = np.random.choice(self.unique_values[feature])

        # Filter (raw) dataset to get degradation over time for one device over
        # a single set of operating conditions
        filter_cond = self.df_raw["device id"] == dev_id
        for feature in feature_list:
            filter_cond = filter_cond & (self.df_raw[feature] == op_conds[feature])
        df_tmp = self.df_raw.loc[filter_cond]

        # Add average W/L ratio to operating conditions dictionary
        op_conds["average w_l ratio"] = df_tmp["average w_l ratio"].iloc[0]

        # Create another temporary dataframe to hold the processed values
        df_tmp2 = df_tmp.drop(
            columns=[
                "device id",
                "n_1 threshold voltage diff",
                "p_1 threshold voltage diff",
            ]
        )

        # Re-order sampled dataframe like self.df
        df_tmp2 = df_tmp2[self.cols_ordered]
        
        # Get rid of unnecessary features
        df_tmp2 = df_tmp2.drop(columns=["average w_l ratio"])

        # Very important: Must re-apply any transformations done in self.df here
        # as well
        df_tmp2["load capacitance"] = df_tmp2["load capacitance"].apply(
            lambda x: np.log10(1e15 * x)
        )  # scaling from F to fF and taking the log
        # df_tmp2["propagation delay diff"] = df_tmp2["propagation delay diff"].apply(
        #     np.log1p
        # )  # taking the log to mitigate distribution non-uniformity
        # df_tmp2 = df_tmp2.fillna(0)  # replace potential NaN values with 0
        
        # Also very important: Check if we need normalization
        if normalize:
            for col in norm_means.keys():
                df_tmp2[col] = (df_tmp2[col] - norm_means[col]) / norm_stds[col]

        # Get sample data
        if ret_tensor:
            X_sample = torch.tensor(
                df_tmp2.drop(self.target_label, axis=1).values, dtype=torch.float32
            )
            y_sample = torch.tensor(
                df_tmp2[[self.target_label]].values, dtype=torch.float32
            )

            X_sample = torch.squeeze(X_sample)
            y_sample = torch.squeeze(y_sample)

            sample_data = (X_sample, y_sample)
        else:
            sample_data = df_tmp2.copy()

        # Plotting
        if plot:
            # Prepare plots
            fig = plt.figure(figsize=(16, 6), dpi=300)
            label = (
                r"$\overline{(W/L)}$="
                + f"{op_conds['average w_l ratio']:.2f},     "
                + r"$C_L=$"
                + f"{op_conds['load capacitance'] * 1e15:.2f} (fF),     "
                + r"$T=$"
                + f"{op_conds['stress temperature']} (C),     "
                + r"$\lambda=$"
                + f"{op_conds['input signal probability']:.1f},     "
                + r"$V_{strs}/V_{DD}=$"
                + f"{op_conds['stress to idle vdd ratio']:.1f}"
            )

            t_stress = df_tmp["stress time"]

            fig.suptitle(label)
            axes = fig.subplots(1, 2)
            axes[0].set_title(
                "Abs. value of change in threshold voltage vs. stress time"
            )
            axes[0].set_xticks(np.arange(min(t_stress), max(t_stress) + 1, 1.0))
            axes[0].set_xlabel("Stress time (years)")
            axes[0].set_ylabel(r"$\left| \Delta V_{th} \right|$ (mV)")
            axes[0].grid()
            axes[1].set_title("Change in gate propagation delay vs. stress time")
            axes[1].set_xticks(np.arange(min(t_stress), max(t_stress) + 1, 1.0))
            axes[1].set_xlabel("Stress time (years)")
            axes[1].set_ylabel(r"$\Delta t_{pd}$ (ps)")
            axes[1].grid()

            # Plot v_th over time
            v_th_p = np.abs(df_tmp["p_1 threshold voltage diff"]) * 1e3
            v_th_n = np.abs(df_tmp["n_1 threshold voltage diff"]) * 1e3
            axes[0].plot(t_stress, v_th_p, c="blue", label="PMOS")
            axes[0].plot(t_stress, v_th_n, c="red", label="NMOS")
            axes[0].legend()

            # Plot propagation delay diff over time
            t_pd = df_tmp["propagation delay diff"]
            axes[1].plot(t_stress, t_pd, c="purple")

        return (dev_id, op_conds, sample_data)

    def init_tensors(self, move_to_gpu=True):
        """Initializes tensors from stored data frame for faster memory
        access."""
        # Get rid of unnecessary features
        df_tmp = self.df.drop(columns=["average w_l ratio"])
        
        self.X = torch.tensor(
            df_tmp.drop(self.target_label, axis=1).values, dtype=torch.float32
        )
        self.y = torch.tensor(df_tmp[[self.target_label]].values, dtype=torch.float32)

        self.X = torch.squeeze(self.X)
        self.y = torch.squeeze(self.y)

        if move_to_gpu:
            self.X = self.X.to(device="cuda")
            self.y = self.y.to(device="cuda")

    def plot_histogram(
        self,
        num_bins: int = 10,
        limits: list[int] | None = None,
        cell_name: str = "standard cell",
        pdf_mode: bool = False,
    ):
        # Re-transform target label to actual value
        df_filtered = self.df.copy()
        # df_filtered["propagation delay diff"] = df_filtered[
        #     "propagation delay diff"
        # ].apply(np.expm1)

        # Filter dataset if specified
        if limits is not None:
            df_filtered = df_filtered[
                (df_filtered[self.target_label] > limits[0])
                & (df_filtered[self.target_label] < limits[1])
            ]

        # Plot histogram
        fig, ax = plt.subplots(figsize=(16, 6), dpi=300)
        df_filtered.hist(column=self.target_label, bins=num_bins, ax=ax, density=pdf_mode)
        ax.set_xlabel(r"$\Delta t_{pd}$ (ps)")
        if pdf_mode:
            ax.set_title(f"PDF of propagation delay shifts for {cell_name}")
            ax.set_ylabel("Probability density")
        else:
            ax.set_title(f"Histogram of propagation delay shifts for {cell_name}")
            ax.set_ylabel("Frequency")

    def plot_correlation_matrix(self, title: str = "Correlation matrix"):
        col_labels = [
            r"$\Delta t_{pd}$",
            r"$C_L$",
            r"$\lambda$",
            r"$V_{strs}/V_{DD}$",
            r"$T$",
            r"$\overline{(W/L)}$",
            r"$t_{strs}$",
        ]
        corr_matrix = self.df.corr(method="pearson")
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))

        fig = plt.figure(figsize=(8, 6), dpi=300)
        sns.heatmap(
            corr_matrix,
            mask=mask,
            annot=True,
            xticklabels=col_labels,
            yticklabels=col_labels,
            cmap="viridis",
            fmt=".2f",
            linewidths=0.5,
            cbar_kws={"shrink": 0.75},
        )
        plt.title(title)

    def print_statistics(self):
        """Prints a list of device specs."""
        print("Number of devices:", self.num_devices)
        print("Load capacitances:", self.unique_values["load capacitance"])
        print("Stress temperatures:", self.unique_values["stress temperature"])
        print(
            "Input signal probabilities:",
            self.unique_values["input signal probability"],
        )
        print(
            "Stress to supply voltage ratios:",
            self.unique_values["stress to idle vdd ratio"],
        )
        print("Max stress time (in years): ", max(self.unique_values["stress time"]))

        print("\n")
        print(
            "Max change in propagation delay (in ps):",
            # np.expm1(self.stats["max"]["propagation delay diff"]),
            self.stats["max"]["propagation delay diff"],
        )
        print(
            "Min change in propagation delay (in ps):",
            # np.expm1(self.stats["min"]["propagation delay diff"]),
            self.stats["min"]["propagation delay diff"],
        )

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int | Tensor) -> Tuple[Tensor, Tensor]:
        if torch.is_tensor(idx):
            idx = int(idx)

        X = self.X[idx]
        y = self.y[idx]

        return X, y
