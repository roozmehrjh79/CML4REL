# Copyright (c) 2025 Roozmehr Jalilian
# SPDX-License-Identifier: Apache-2.0
# Technology node-specific device parameters

# Note: For CMOS transistors: c_ox = e_ox * e_0 / t_ox
NANGATE_45NM_SS_VTL = {
    "device type": "CMOS",
    "n-channel specs": {
        # Process-specific
        "process": {
            "v_th_0": 0.347,
            "mu": 0.044,
            "e_ox": 3.9,
            "t_ox": 1.17e-9,
            "w": 415e-9,
            "l": 50e-9,
        },
        # BTI-specific
        "bti": {
            "a": 0.9e-3 * 10,
            "b": 1e-2 * 10,
            "c": 1.0,
            "d": 1.0,
            "m": 3.0,
            "n": 0.4,
            "e_a": 0.15,
        },
        # HCI-specific
        "hci": {
            "v_0": 0.2 * 10,
            "a": 5e19,
            "e_a": 0.4,
            "gamma_1": 2.5,
            "gamma_2": 9,
            "m_0": 0.8,
            "tau_m": 1e4,
            "k": 0.036,
        },
    },
    "p-channel specs": {
        # Process-specific
        "process": {
            "v_th_0": -0.3271,
            "mu": 0.02,
            "e_ox": 3.9,
            "t_ox": 1.3e-9,
            "w": 630e-9,
            "l": 50e-9,
        },
        # BTI-specific
        "bti": {
            "a": 6e-3 * 10,
            "b": 1e-2 * 10,
            "c": 1.0,
            "d": 1.0,
            "m": 3.0,
            "n": 0.4,
            "e_a": 0.15,
        },
        # HCI-specific
        "hci": {
            "v_0": 0.03 * 10,
            "a": 5e19,
            "e_a": 0.4,
            "gamma_1": 2.5,
            "gamma_2": 9,
            "m_0": 0.8,
            "tau_m": 1e4,
            "k": 0.036,
        },
    },
    "operational": {
        "vdd": 0.95,
        "c_load_min": 0.4e-15,
        "c_load_max": 60e-15,
    },
}

NANGATE_45NM_TT_VTL = {
    "device type": "CMOS",
    "n-channel specs": {
        # Process-specific
        "process": {
            "v_th_0": 0.322,
            "mu": 0.045,
            "e_ox": 3.9,
            "t_ox": 1.14e-9,
            "w": 415e-9,
            "l": 50e-9,
        },
        # BTI-specific
        "bti": {
            "a": 0.9e-3 * 10,
            "b": 1e-2 * 10,
            "c": 1.0,
            "d": 1.0,
            "m": 3.0,
            "n": 0.4,
            "e_a": 0.15,
        },
        # HCI-specific
        "hci": {
            "v_0": 0.2 * 10,
            "a": 5e19,
            "e_a": 0.4,
            "gamma_1": 2.5,
            "gamma_2": 9,
            "m_0": 0.8,
            "tau_m": 1e4,
            "k": 0.036,
        },
    },
    "p-channel specs": {
        # Process-specific
        "process": {
            "v_th_0": -0.3021,
            "mu": 0.02,
            "e_ox": 3.9,
            "t_ox": 1.26e-9,
            "w": 630e-9,
            "l": 50e-9,
        },
        # BTI-specific
        "bti": {
            "a": 6e-3 * 10,
            "b": 1e-2 * 10,
            "c": 1.0,
            "d": 1.0,
            "m": 3.0,
            "n": 0.4,
            "e_a": 0.15,
        },
        # HCI-specific
        "hci": {
            "v_0": 0.03 * 10,
            "a": 5e19,
            "e_a": 0.4,
            "gamma_1": 2.5,
            "gamma_2": 9,
            "m_0": 0.8,
            "tau_m": 1e4,
            "k": 0.036,
        },
    },
    "operational": {
        "vdd": 1.1,
        "c_load_min": 0.4e-15,
        "c_load_max": 60e-15,
    },
}

NANGATE_45NM_FF_VTL = {
    "device type": "CMOS",
    "n-channel specs": {
        # Process-specific
        "process": {
            "v_th_0": 0.297,
            "mu": 0.046,
            "e_ox": 3.9,
            "t_ox": 1.1e-9,
            "w": 415e-9,
            "l": 50e-9,
        },
        # BTI-specific
        "bti": {
            "a": 0.9e-3 * 10,
            "b": 1e-2 * 10,
            "c": 1.0,
            "d": 1.0,
            "m": 3.0,
            "n": 0.4,
            "e_a": 0.15,
        },
        # HCI-specific
        "hci": {
            "v_0": 0.2 * 10,
            "a": 5e19,
            "e_a": 0.4,
            "gamma_1": 2.5,
            "gamma_2": 9,
            "m_0": 0.8,
            "tau_m": 1e4,
            "k": 0.036,
        },
    },
    "p-channel specs": {
        # Process-specific
        "process": {
            "v_th_0": -0.2771,
            "mu": 0.02,
            "e_ox": 3.9,
            "t_ox": 1.22e-9,
            "w": 630e-9,
            "l": 50e-9,
        },
        # BTI-specific
        "bti": {
            "a": 6e-3 * 10,
            "b": 1e-2 * 10,
            "c": 1.0,
            "d": 1.0,
            "m": 3.0,
            "n": 0.4,
            "e_a": 0.15,
        },
        # HCI-specific
        "hci": {
            "v_0": 0.03 * 10,
            "a": 5e19,
            "e_a": 0.4,
            "gamma_1": 2.5,
            "gamma_2": 9,
            "m_0": 0.8,
            "tau_m": 1e4,
            "k": 0.036,
        },
    },
    "operational": {
        "vdd": 1.25,
        "c_load_min": 0.4e-15,
        "c_load_max": 60e-15,
    },
}

# Note: For Tri-Gate FinFETs, effective weight is calculated as follows:
# W_eff = 2 * H_fin + T_fin
# where H_fin is fin height and T_fin is fin thickness

ASAP_7NM_SS_LVT = {
    "device type": "FinFET",
    "n-channel specs": {
        # Process-specific
        "process": {
            "v_th_0": 0.267,
            "mu": 0.0273,
            "e_ox": 3.9,
            "t_ox": 1.80e-9,
            "h_fin": 3e-8,
            "t_fin": 6e-9,
            "l": 2.1e-8,
        },
        # HCI-specific
        "hci": {
            "v_0": 0.16 * 10,
            "a": 6e19,
            "e_a": 0.45,
            "gamma_1": 2.5,
            "gamma_2": 9,
            "m_0": 0.8,
            "tau_m": 1e4,
            "k": 0.036,
        },
    },
    "p-channel specs": {
        # Process-specific
        "process": {
            "v_th_0": -0.2471,
            "mu": 0.0217,
            "e_ox": 3.9,
            "t_ox": 1.85e-9,
            "h_fin": 3e-8,
            "t_fin": 6e-9,
            "l": 2.1e-8,
        },
        # BTI-specific
        "bti": {
            "a": 3e-3 * 10,
            "b": 0.5e-2 * 10,
            "c": 1.0,
            "d": 1.0,
            "m": 3.0,
            "n": 0.48,
            "e_a": 0.15,
        },
        # HCI-specific
        "hci": {
            "v_0": 0.024 * 10,
            "a": 6e19,
            "e_a": 0.45,
            "gamma_1": 2.5,
            "gamma_2": 9,
            "m_0": 0.8,
            "tau_m": 1e4,
            "k": 0.036,
        },
    },
    "operational": {
        "vdd": 0.75,
        "c_load_min": 0.4e-15,
        "c_load_max": 60e-15,
    },
}

ASAP_7NM_TT_LVT = {
    "device type": "FinFET",
    "n-channel specs": {
        # Process-specific
        "process": {
            "v_th_0": 0.242,
            "mu": 0.0283,
            "e_ox": 3.9,
            "t_ox": 1.80e-9,
            "h_fin": 3.2e-8,
            "t_fin": 6.5e-9,
            "l": 2.1e-8,
        },
        # HCI-specific
        "hci": {
            "v_0": 0.16 * 10,
            "a": 6e19,
            "e_a": 0.45,
            "gamma_1": 2.5,
            "gamma_2": 9,
            "m_0": 0.8,
            "tau_m": 1e4,
            "k": 0.036,
        },
    },
    "p-channel specs": {
        # Process-specific
        "process": {
            "v_th_0": -0.2221,
            "mu": 0.0227,
            "e_ox": 3.9,
            "t_ox": 1.85e-9,
            "h_fin": 3.2e-8,
            "t_fin": 6.5e-9,
            "l": 2.1e-8,
        },
        # BTI-specific
        "bti": {
            "a": 3e-3 * 10,
            "b": 0.5e-2 * 10,
            "c": 1.0,
            "d": 1.0,
            "m": 3.0,
            "n": 0.48,
            "e_a": 0.15,
        },
        # HCI-specific
        "hci": {
            "v_0": 0.024 * 10,
            "a": 6e19,
            "e_a": 0.45,
            "gamma_1": 2.5,
            "gamma_2": 9,
            "m_0": 0.8,
            "tau_m": 1e4,
            "k": 0.036,
        },
    },
    "operational": {
        "vdd": 0.7,
        "c_load_min": 0.4e-15,
        "c_load_max": 60e-15,
    },
}

ASAP_7NM_FF_LVT = {
    "device type": "FinFET",
    "n-channel specs": {
        # Process-specific
        "process": {
            "v_th_0": 0.217,
            "mu": 0.0293,
            "e_ox": 3.9,
            "t_ox": 1.80e-9,
            "h_fin": 3.4e-8,
            "t_fin": 7e-9,
            "l": 2.1e-8,
        },
        # HCI-specific
        "hci": {
            "v_0": 0.16 * 10,
            "a": 6e19,
            "e_a": 0.45,
            "gamma_1": 2.5,
            "gamma_2": 9,
            "m_0": 0.8,
            "tau_m": 1e4,
            "k": 0.036,
        },
    },
    "p-channel specs": {
        # Process-specific
        "process": {
            "v_th_0": -0.2071,
            "mu": 0.0237,
            "e_ox": 3.9,
            "t_ox": 1.85e-9,
            "h_fin": 3.4e-8,
            "t_fin": 7e-9,
            "l": 2.1e-8,
        },
        # BTI-specific
        "bti": {
            "a": 3e-3 * 10,
            "b": 0.5e-2 * 10,
            "c": 1.0,
            "d": 1.0,
            "m": 3.0,
            "n": 0.48,
            "e_a": 0.15,
        },
        # HCI-specific
        "hci": {
            "v_0": 0.024 * 10,
            "a": 6e19,
            "e_a": 0.45,
            "gamma_1": 2.5,
            "gamma_2": 9,
            "m_0": 0.8,
            "tau_m": 1e4,
            "k": 0.036,
        },
    },
    "operational": {
        "vdd": 0.75,
        "c_load_min": 0.4e-15,
        "c_load_max": 60e-15,
    },
}

FREEPDK_15NM = {
    "device type": "FinFET",
    "n-channel specs": {
        # Process-specific
        "process": {
            "v_th_0": 0.272,
            "mu": 0.052,
            "e_ox": 3.9,
            "t_ox": 1.3e-9,
            "h_fin": 2.3e-8,
            "t_fin": 1e-8,
            "l": 1.8e-8,
        },
        # HCI-specific
        "hci": {
            "v_0": 0.176 * 10,
            "a": 6e19,
            "e_a": 0.45,
            "gamma_1": 2.5,
            "gamma_2": 9,
            "m_0": 0.8,
            "tau_m": 1e4,
            "k": 0.036,
        },
    },
    "p-channel specs": {
        # Process-specific
        "process": {
            "v_th_0": -0.2521,
            "mu": 0.0336,
            "e_ox": 3.9,
            "t_ox": 1.3e-9,
            "h_fin": 2.3e-8,
            "t_fin": 1e-8,
            "l": 1.8e-8,
        },
        # BTI-specific
        "bti": {
            "a": 4e-3 * 10,
            "b": 0.8e-2 * 10,
            "c": 1.0,
            "d": 1.0,
            "m": 3.0,
            "n": 0.44,
            "e_a": 0.15,
        },
        # HCI-specific
        "hci": {
            "v_0": 0.024 * 10,
            "a": 5.4e19,
            "e_a": 0.45,
            "gamma_1": 2.5,
            "gamma_2": 9,
            "m_0": 0.8,
            "tau_m": 1e4,
            "k": 0.036,
        },
    },
    "operational": {
        "vdd": 0.8,
        "c_load_min": 0.4e-15,
        "c_load_max": 60e-15,
    },
}
