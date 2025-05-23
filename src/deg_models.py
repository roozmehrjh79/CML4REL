# Copyright (c) 2025 Roozmehr Jalilian
# SPDX-License-Identifier: Apache-2.0
# Degradation models

from constants import BOLTZMANN_CONST_EV, NEAR_ZERO
import numpy as np


def bti_v_th_shift_empirical(
    a: float,
    b: float,
    c: float,
    d: float,
    m: float,
    n: float,
    e_a: float,
    vdd: float,
    p_in: float,
    temp: float,
    time: float,
) -> float:
    """
    Calculates threshold voltage shift due to BTI, taken from [1]_. Supports
    recovery by taking in 'effective' stress time.

    Parameters
    ----------
    a : float
        Prefactor for bulk trap generation
    b : float
        Device-specific coefficient
    c : float
        Device-specific coefficient
    d : float
        Device-specific coefficient
    m : float
        Voltage exponent coefficient (device-specific)
    n : float
        Time exponent coefficient (device-specific)
    e_a : float
        Activation energy
    vdd : float
        Supply voltage during stress (in Volts)
    p_in: float
        Input signal probability; determines effective stress time
    temp : float
        Stress temperature (in Kelvins)
    time : float
        Stress time (in seconds)

    Returns
    -------
    float
        Induced shift in the threshold voltage

    References
    ----------
    .. [1] M. Zheng et al., DOI: 10.1016/j.microrel.2023.115254
    """
    if p_in < 1e-5:  # prevents numerical errors
        return 0.0

    t_eff = time * p_in  # effective stress time
    dv_th = (
        (a * (t_eff**n) + b * np.log(c * t_eff + d))
        * (vdd**m)
        * np.exp(-e_a / (BOLTZMANN_CONST_EV * temp))
    )

    return dv_th


def hci_v_th_shift_empirical(
    v_0: float,
    a: float,
    e_a: float,
    gamma_1: float,
    gamma_2: float,
    vdd: float,
    m_0: float,
    tau_m: float,
    k: float,
    p_in: float,
    temp: float,
    time: float,
) -> float:
    """
    Calculates threshold voltage shift due to HCI, taken from [1]_.

    Parameters
    ----------
    v_0 : float
        Maximum threshold voltage shift (in Volts)
    a : float
        Prefactor for bulk trap generation
    e_a : float
        Activation energy
    gamma_1 : float
        Acceleration factor
    gamma_2 : float
        Acceleration factor
    m_0 : float
        Device-specific coefficient
    tau_m : float
        Device-specific coefficient
    k : float
        Device-specific coefficient
    vdd : float
        Supply voltage during stress (in Volts)
    p_in: float
        Input signal probability; determines effective stress time
    temp : float
        Stress temperature (in Kelvins)
    time : float
        Stress time (in seconds)

    Returns
    -------
    float
        Induced shift in the threshold voltage

    References
    ----------
    .. [1] Y. Wang et al., DOI: 10.3390/electronics11213601
    """
    if p_in < 1e-5:  # prevents numerical errors
        return 0.0

    t_eff = time * p_in  # effective stress time
    m = m_0 * np.exp(-((t_eff / tau_m) ** k))
    tau = (
        a
        * np.exp(-e_a / (BOLTZMANN_CONST_EV * temp))
        * np.exp((gamma_1 - gamma_2) * vdd)
    )
    dv_th = v_0 * (1 - np.exp(-((t_eff / tau) ** m)))

    return dv_th
