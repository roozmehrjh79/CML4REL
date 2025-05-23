# Copyright (c) 2025 Roozmehr Jalilian
# SPDX-License-Identifier: Apache-2.0
# Utility functions
from pandas import Timedelta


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
