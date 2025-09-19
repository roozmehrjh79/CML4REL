# Copyright (c) 2025 Roozmehr Jalilian
# SPDX-License-Identifier: Apache-2.0
# Gerabaldi-compatible aging-aware delay models for various standard cells

import os
import sys
from typing import Dict
import numpy as np

# Path configuration
sys.path.insert(0, os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../gerabaldi")))
import gerabaldi
from gerabaldi.models import *

from deg_models import bti_v_th_shift_empirical, hci_v_th_shift_empirical
from utils import calc_var
from constants import CELSIUS_TO_KELVIN, VACUUM_PERMITTIVITY

P_VAR_DEFAULT = 0.00001
VAR_TEMP_DEFAULT = 0.00003
VAR_VDD_DEFAULT = 0.00003
VAR_WORKLOAD_DEFAULT = 0.00003
WORKLOAD_ZERO_VAL = 1e-8


class StdCell:
    def __init__(
            self,
            num_nmos: int,
            num_pmos: int,
            device_type: str = "CMOS",
            c_load_type: str = "deterministic",
    ):
        self.params = {
            "device type": device_type,
            "c_load type": c_load_type,
            "n-channel specs": {
                # Process-specific
                "process": {
                    "v_th_0": 0,
                    "mu": 0,
                    "e_ox": 0,
                    "t_ox": 0,
                    "w": 0,
                    "h_fin": 0,
                    "t_fin": 0,
                    "l": 0,
                },
                # BTI-specific
                "bti": {
                    "a": 0,
                    "b": 0,
                    "c": 0,
                    "d": 0,
                    "m": 0,
                    "n": 0,
                    "e_a": 0,
                },
                # HCI-specific
                "hci": {
                    "v_0": 0,
                    "a": 0,
                    "e_a": 0,
                    "gamma_1": 0,
                    "gamma_2": 0,
                    "m_0": 0,
                    "tau_m": 0,
                    "k": 0,
                },
            },
            "p-channel specs": {
                # Process-specific
                "process": {
                    "v_th_0": 0,
                    "mu": 0,
                    "e_ox": 0,
                    "t_ox": 0,
                    "w": 0,
                    "h_fin": 0,
                    "t_fin": 0,
                    "l": 0,
                },
                # BTI-specific
                "bti": {
                    "a": 0,
                    "b": 0,
                    "c": 0,
                    "d": 0,
                    "m": 0,
                    "n": 0,
                    "e_a": 0,
                },
                # HCI-specific
                "hci": {
                    "v_0": 0,
                    "a": 0,
                    "e_a": 0,
                    "gamma_1": 0,
                    "gamma_2": 0,
                    "m_0": 0,
                    "tau_m": 0,
                    "k": 0,
                },
            },
            "operational": {
                "vdd_stress": 0.0,
                "vdd_idle": 0.0,
                "workload": 0.0,
                "temp_stress": 0.0,
                "temp_idle": 0.0,
                "c_load": 0.0,
                "c_load_min": 0.0,
                "c_load_max": 0.0,
            },
        }
        self.dev_model: DeviceMdl
        self.deg_test: TestSpec
        self.test_env: PhysTestEnv
        self.degradable_params: list[str] = [
                                                f"v_th_n_{i + 1}" for i in
                                                range(num_nmos)
                                            ] + [f"v_th_p_{i + 1}" for i in
                                                 range(num_pmos)]
        self.measurable_params: list[str] = [
            "w_n",
            "w_p",
            "t_fin_n",
            "t_fin_p",
            "h_fin_n",
            "h_fin_p",
            "l_n",
            "l_p",
            "c_l",
        ]

    def set_params(
            self, param_type: str, param_subtype: str | None,
            params: Dict[str, float] | str
    ):
        """
        Sets process-dependent and operational cell parameters.

        Parameters
        ----------
        param_type : str
            Type of input parameter dictionary; must be `'device type'`, `'n-channel
            specs'`, `'p-channel specs'`, or `'operational'`
        param_subtype : str | None
            Subtype of input parameter dictionary; must be `"process"` for
            process-dependant params, `"bti"`/`"hci"` for aging-related params,
            or `None` for operational params and device/load type
        params : Dict[str, float] | str
            Input parameter dictionary (or a string in case of device type)
        """
        if param_type in self.params:
            if param_type in ["device type", "c_load type"]:
                self.params[param_type] = params
            else:
                if param_subtype is None:
                    for k, v in params.items():
                        if k in self.params[param_type]:
                            self.params[param_type][k] = v
                elif param_subtype in self.params[param_type]:
                    for k, v in params.items():
                        if k in self.params[param_type][param_subtype]:
                            self.params[param_type][param_subtype][k] = v

    def validate_params(self):
        """
        Checks model parameters' integrity and fixes them if necessary.
        """
        pass

    def v_th_n_eqn(self, init: float, bti_shift: float, hci_shift: float,
                   cond: float) -> float:
        """
        Computes n-channel threshold voltage degradation over time.

        Parameters
        ----------
        init : float
            Initial threshold voltage value
        bti_shift : float
            Voltage shift due to PBTI
        hci_shift : float
            Voltage shift due to nHCI
        cond : float
            Random variable condition (used in Gerabaldi)

        Returns
        -------
        float
            Degraded value of the threshold voltage
        """
        return init + bti_shift + hci_shift + cond

    def v_th_p_eqn(
            self, init: float, bti_shift: float, hci_shift: float, cond: float
    ) -> float:
        """
        Computes p-channel threshold voltage degradation over time.

        Parameters
        ----------
        init : float
            Initial threshold voltage value
        bti_shift : float
            Voltage shift due to NBTI
        hci_shift : float
            Voltage shift due to pHCI
        cond : float
            Random variable condition (used in Gerabaldi)

        Returns
        -------
        float
            Degraded value of the threshold voltage
        """
        return init - bti_shift - hci_shift + cond

    def identity_eqn(self, init: float, cond: float) -> float:
        """
        Default equation for shared, non-degradable stochastic parameters in
        the circuit.

        Parameters
        ----------
        init : float
            Initial value of the stochastic variable
        cond : float
            Random variable condition (used in Gerabaldi)

        Returns
        -------
        float
            A value which is identical to the initial value of the given parameter
        """
        return init + cond

    def no_wearout_eqn(self, time: float) -> float:
        """
        Default no-wearout equation for non-degradable stochastic parameters in
        the circuit.
        """
        return 0.0

    def wl_avg_ratio_eqn(
            self, w_n, w_p, t_fin_n, t_fin_p, h_fin_n, h_fin_p, l_n, l_p
    ) -> float:
        """
        Computes average width to length ratio for a given device.
        """
        if self.params["device type"] == "CMOS":
            w_eff_n = w_n
            w_eff_p = w_p
        else:  # FinFET
            w_eff_n = 2 * h_fin_n + t_fin_n
            w_eff_p = 2 * h_fin_p + t_fin_p

        return 0.5 * ((w_eff_n / l_n) + (w_eff_p / l_p))

    def prop_delay_eqn(self, *args, **kwargs) -> float:
        """
        Blank template for standard cell propagation delay computation. This
        function should be appropriately modified in any classes inheriting this class.

        Returns
        -------
        float
            Computed propagation delay
        """
        return 0.0

    def bti_deg_mdl(self, channel_type: str, p_var: float) -> DegMechMdl:
        """
        Generates a BTI degradation model for Gerabaldi.

        Parameters
        ----------
        channel_type : str
            Device channel type; must be either `'n'` or `'p'`
        p_var : float
            Process variation; must be a number in range `[0, 1]`

        Returns
        -------
        DegMechMdl
            Gerabaldi-compatible degradation model
        """
        # Check the validity of input arguments
        if channel_type == "n":
            target_specs = "n-channel specs"
        elif channel_type == "p":
            target_specs = "p-channel specs"
        else:
            raise ValueError(
                "Invalid channel type provided. Value must be either 'n' or 'p'."
            )

        if (p_var > 1) or (p_var < 0):
            raise ValueError(
                "Invalid process variation provided. Value must be in range [0, 1]."
            )

        bti_shift = DegMechMdl(
            bti_v_th_shift_empirical,
            time_unit="hours",
            a=LatentVar(
                Normal(
                    self.params[target_specs]["bti"]["a"],
                    calc_var(self.params[target_specs]["bti"]["a"], 0.05),
                )
            ),
            b=LatentVar(
                Normal(
                    self.params["p-channel specs"]["bti"]["b"],
                    calc_var(
                        self.params[target_specs]["bti"]["b"],
                        P_VAR_DEFAULT,
                    ),
                )
            ),
            c=LatentVar(
                Normal(
                    self.params[target_specs]["bti"]["c"],
                    calc_var(
                        self.params[target_specs]["bti"]["c"],
                        P_VAR_DEFAULT,
                    ),
                )
            ),
            d=LatentVar(
                Normal(
                    self.params[target_specs]["bti"]["d"],
                    calc_var(
                        self.params[target_specs]["bti"]["d"],
                        P_VAR_DEFAULT,
                    ),
                )
            ),
            m=LatentVar(
                Normal(
                    self.params[target_specs]["bti"]["m"],
                    calc_var(
                        self.params[target_specs]["bti"]["m"],
                        P_VAR_DEFAULT,
                    ),
                )
            ),
            n=LatentVar(
                Normal(
                    self.params[target_specs]["bti"]["n"],
                    calc_var(
                        self.params[target_specs]["bti"]["n"],
                        P_VAR_DEFAULT,
                    ),
                )
            ),
            e_a=LatentVar(
                Normal(
                    self.params[target_specs]["bti"]["e_a"],
                    calc_var(self.params[target_specs]["bti"]["e_a"], 0.03),
                )
            ),
        )

        return bti_shift

    def hci_deg_mdl(self, channel_type: str, p_var: float) -> DegMechMdl:
        """
        Generates a HCI degradation model for Gerabaldi.

        Parameters
        ----------
        channel_type : str
            Device channel type; must be either `'n'` or `'p'`
        p_var : float
            Process variation; must be a number in range `[0, 1]`

        Returns
        -------
        DegMechMdl
            Gerabaldi-compatible degradation model
        """
        # Check the validity of input arguments
        if channel_type == "n":
            target_specs = "n-channel specs"
        elif channel_type == "p":
            target_specs = "p-channel specs"
        else:
            raise ValueError(
                "Invalid channel type provided. Value must be either 'n' or 'p'."
            )

        if (p_var > 1) or (p_var < 0):
            raise ValueError(
                "Invalid process variation provided. Value must be in range [0, 1]."
            )

        hci_shift = DegMechMdl(
            hci_v_th_shift_empirical,
            time_unit="hours",
            v_0=LatentVar(
                Normal(
                    self.params[target_specs]["hci"]["v_0"],
                    calc_var(self.params[target_specs]["hci"]["v_0"], 0.05),
                )
            ),
            a=LatentVar(
                Normal(
                    self.params[target_specs]["hci"]["a"],
                    calc_var(self.params[target_specs]["hci"]["a"], 0.05),
                )
            ),
            e_a=LatentVar(
                Normal(
                    self.params[target_specs]["hci"]["e_a"],
                    calc_var(self.params[target_specs]["hci"]["e_a"], 0.03),
                )
            ),
            gamma_1=LatentVar(
                Normal(
                    self.params[target_specs]["hci"]["gamma_1"],
                    calc_var(
                        self.params[target_specs]["hci"]["gamma_1"],
                        P_VAR_DEFAULT,
                    ),
                )
            ),
            gamma_2=LatentVar(
                Normal(
                    self.params[target_specs]["hci"]["gamma_2"],
                    calc_var(
                        self.params[target_specs]["hci"]["gamma_2"],
                        P_VAR_DEFAULT,
                    ),
                )
            ),
            m_0=LatentVar(
                Normal(
                    self.params[target_specs]["hci"]["m_0"],
                    calc_var(
                        self.params[target_specs]["hci"]["m_0"],
                        P_VAR_DEFAULT,
                    ),
                )
            ),
            tau_m=LatentVar(
                Normal(
                    self.params[target_specs]["hci"]["tau_m"],
                    calc_var(
                        self.params[target_specs]["hci"]["tau_m"],
                        P_VAR_DEFAULT,
                    ),
                )
            ),
            k=LatentVar(
                Normal(
                    self.params[target_specs]["hci"]["k"],
                    calc_var(
                        self.params[target_specs]["hci"]["k"],
                        P_VAR_DEFAULT,
                    ),
                )
            ),
        )

        return hci_shift

    def get_deg_mech_mdls(
            self, channel_type: str, p_var: float
    ) -> Dict[str, DegMechMdl]:
        """
        Generates models for degradation mechanisms for an arbitrary device.

        Parameters
        ----------
        channel_type : str
            Device channel type; must be either `'n'` or `'p'`
        p_var : float
            Process variation; must be a number in range `[0, 1]`

        Returns
        -------
        Dict[str, DegMechMdl]
            A dictionary containing the specifics of different mechanisms
        """
        deg_mech_mdls = {}
        deg_mech_mdls["hci_shift"] = self.hci_deg_mdl(channel_type, p_var)
        deg_mech_mdls["bti_shift"] = self.bti_deg_mdl(channel_type, p_var)

        return deg_mech_mdls

    def get_prop_delay_mdl(self, p_var: float) -> CircPrmMdl:
        # Set model
        prop_delay_mdl = CircPrmMdl(
            self.prop_delay_eqn,
            mu_n=LatentVar(
                Normal(
                    self.params["n-channel specs"]["process"]["mu"],
                    calc_var(
                        self.params["n-channel specs"]["process"]["mu"],
                        P_VAR_DEFAULT
                    ),
                )
            ),
            mu_p=LatentVar(
                Normal(
                    self.params["p-channel specs"]["process"]["mu"],
                    calc_var(
                        self.params["p-channel specs"]["process"]["mu"],
                        P_VAR_DEFAULT
                    ),
                )
            ),
            e_ox_n=LatentVar(
                deter_val=self.params["n-channel specs"]["process"]["e_ox"]
            ),
            e_ox_p=LatentVar(
                deter_val=self.params["p-channel specs"]["process"]["e_ox"]
            ),
            t_ox_n=LatentVar(
                Normal(
                    self.params["n-channel specs"]["process"]["t_ox"],
                    calc_var(self.params["n-channel specs"]["process"]["t_ox"],
                             0.05),
                )
            ),
            t_ox_p=LatentVar(
                Normal(
                    self.params["p-channel specs"]["process"]["t_ox"],
                    calc_var(self.params["p-channel specs"]["process"]["t_ox"],
                             0.03),
                )
            ),
        )

        return prop_delay_mdl

    def configure_dev_model(self, p_var: float = 0.01):
        dev_mdl_dict = {}
        # Degradable parameters
        for deg_param in self.degradable_params:
            # Set channel type & its associated v_th_0 and v_th equation based on current param
            if "_p_" in deg_param:
                v_th_0 = self.params["p-channel specs"]["process"]["v_th_0"]
                channel = "p"
                compute_eqn = self.v_th_p_eqn
            elif "_n_" in deg_param:
                v_th_0 = self.params["n-channel specs"]["process"]["v_th_0"]
                channel = "n"
                compute_eqn = self.v_th_n_eqn

            # Add entry to device model dictionary
            dev_mdl_dict[deg_param] = DegPrmMdl(
                deg_mech_mdls=self.get_deg_mech_mdls(channel_type=channel,
                                                     p_var=p_var),
                init_val_mdl=InitValMdl(
                    init_val=LatentVar(
                        Normal(
                            v_th_0,
                            calc_var(v_th_0, 0.1),
                        )
                    )
                ),
                compute_eqn=compute_eqn,
            )

        # Non-degradable, measurable parameters
        for meas_param in self.measurable_params:
            if ("_n" in meas_param) or ("_p" in meas_param):
                channel = meas_param[-1]  # `n` or `p`
                param_name_base = meas_param[
                    :-2]  # get rid of `_n` or `_p` suffix
                base_val = self.params[f"{channel}-channel specs"]["process"][
                    param_name_base
                ]

                dev_mdl_dict[meas_param] = DegPrmMdl(
                    deg_mech_mdls={
                        "no wear-out": DegMechMdl(
                            self.no_wearout_eqn, time_unit="hours"
                        )
                    },
                    init_val_mdl=InitValMdl(
                        init_val=LatentVar(
                            Normal(base_val, calc_var(base_val, 0.01)))
                    ),
                )
            elif meas_param == "c_l":
                base_val = self.params["operational"]["c_load"]
                upper_bound = self.params["operational"]["c_load_max"]
                lower_bound = self.params["operational"]["c_load_min"]

                if self.params["c_load type"] == "deterministic":
                    latent_var = LatentVar(deter_val=base_val)
                else:  # stochastic
                    latent_var = LatentVar(Uniform(lower_bound, upper_bound))

                dev_mdl_dict["c_l"] = DegPrmMdl(
                    deg_mech_mdls={
                        "no wear-out": DegMechMdl(
                            self.no_wearout_eqn, time_unit="hours"
                        )
                    },
                    init_val_mdl=InitValMdl(init_val=latent_var),
                )

        # Target measurable circuit parameters
        dev_mdl_dict["prop_delay"] = self.get_prop_delay_mdl(p_var)
        dev_mdl_dict["wl_avg_ratio"] = CircPrmMdl(self.wl_avg_ratio_eqn)

        # Finalize device model
        self.dev_model = DeviceMdl(dev_mdl_dict)

    def configure_workload(self, num_devices: int = 1, t_end: int = 10):
        # Initializations
        p_in = self.params["operational"]["workload"]
        v_stress = self.params["operational"]["vdd_stress"]
        v_idle = self.params["operational"]["vdd_idle"]
        temp_stress = self.params["operational"][
                          "temp_stress"] + CELSIUS_TO_KELVIN
        temp_idle = self.params["operational"]["temp_idle"] + CELSIUS_TO_KELVIN
        # Variations across devices
        var_workload = VAR_WORKLOAD_DEFAULT
        var_temp = VAR_TEMP_DEFAULT
        var_vdd = VAR_VDD_DEFAULT

        # Define measurements
        init_meas = MeasSpec(
            {
                "wl_avg_ratio": num_devices,
                "c_l": num_devices,
                "v_th_n_1": num_devices,
                "v_th_p_1": num_devices,
                "prop_delay": num_devices,
            },
            {
                "p_in": p_in,
                "temp": temp_idle,
                "vdd": v_idle,
            },
            "Initial measurement",
        )
        full_meas = MeasSpec(
            {
                "v_th_n_1": num_devices,
                "v_th_p_1": num_devices,
                "prop_delay": num_devices,
            },
            {
                "p_in": p_in,
                "temp": temp_idle,
                "vdd": v_idle,
            },
            "Full measurement",
        )

        # Define stress phase
        t_stress = 24 * 30  # stress time per month (in hours)
        stress_phase = StrsSpec(
            {
                "p_in": p_in,
                "temp": temp_stress,
                "vdd": v_stress,
            },
            t_stress,
            "Stress Phase",
            time_unit="hours",
        )

        # Construct the degradation test
        self.deg_test = TestSpec(
            [init_meas], num_chps=1, num_lots=1, name="Custom degradation test"
        )

        for _ in range(t_end):  # repeat cycle for `t_end` years
            self.deg_test.append_steps(
                stress_phase,
                loop_for_duration=24 * 30 * 12,
                time_unit="hours",
            )
            self.deg_test.append_steps([full_meas], time_unit="hours")

        # Define test environment
        self.test_env = PhysTestEnv(
            env_vrtns={
                "p_in": EnvVrtnMdl(dev_vrtn_mdl=Normal(0, var_workload)),
                "temp": EnvVrtnMdl(dev_vrtn_mdl=Normal(0, var_temp)),
                "vdd": EnvVrtnMdl(dev_vrtn_mdl=Normal(0, var_vdd)),
            }
        )

    def simulate_degradation(self) -> SimReport:
        test_result = gerabaldi.simulate(self.deg_test, self.dev_model,
                                         self.test_env)
        return test_result


class Nand2(StdCell):
    def __init__(self):
        super().__init__(num_nmos=2, num_pmos=2)

    def prop_delay_eqn(
            self,
            v_th_n_1: float,
            v_th_n_2: float,
            v_th_p_1: float,
            v_th_p_2: float,
            mu_n: float,
            mu_p: float,
            e_ox_n: float,
            e_ox_p: float,
            t_ox_n: float,
            t_ox_p: float,
            w_n: float,
            w_p: float,
            h_fin_n: float,
            h_fin_p: float,
            t_fin_n: float,
            t_fin_p: float,
            l_n: float,
            l_p: float,
            c_l: float,
            vdd: float,
    ) -> float:
        # Oxide capacitances
        c_ox_n = (e_ox_n * VACUUM_PERMITTIVITY) / t_ox_n
        c_ox_p = (e_ox_p * VACUUM_PERMITTIVITY) / t_ox_p

        # Effective transistor widths
        if self.params["device type"] == "CMOS":
            w_eff_n = w_n
            w_eff_p = w_p
        else:  # for FinFET
            w_eff_n = 2 * h_fin_n + t_fin_n
            w_eff_p = 2 * h_fin_p + t_fin_p

        # Internal resistances
        beta_n = mu_n * (w_eff_n / l_n) * c_ox_n
        beta_p = mu_p * (w_eff_p / l_p) * c_ox_p
        r_n1 = 1 / (beta_n * (vdd - v_th_n_1))
        r_n2 = 1 / (beta_n * (vdd - v_th_n_2))
        r_p1 = 1 / (beta_p * (vdd + v_th_p_1))
        r_p2 = 1 / (beta_p * (vdd + v_th_p_2))

        # Internal/output capacitances
        # c_g ~= c_ox * w * l
        # c_s, c_d ~= 0.5 * c_g
        c_sn = c_dn = 0.5 * c_ox_n * w_eff_n * l_n
        c_dp = 0.5 * c_ox_p * w_eff_p * l_p
        c_x = c_sn + c_dn
        c_out = c_l + c_dn + 2 * c_dp

        # Time constants
        tau_n = (r_n1 + r_n2) * c_out + r_n2 * c_x
        tau_p = np.maximum(r_p1, r_p2) * c_out
        scaling_factor = 16.28e12  # scales from ps to s & fits _X1 NanGate data

        return scaling_factor * (tau_p + tau_n) * np.log(2) / 2


class Nor2(StdCell):
    def __init__(self):
        super().__init__(num_nmos=2, num_pmos=2)

    def prop_delay_eqn(
            self,
            v_th_n_1: float,
            v_th_n_2: float,
            v_th_p_1: float,
            v_th_p_2: float,
            mu_n: float,
            mu_p: float,
            e_ox_n: float,
            e_ox_p: float,
            t_ox_n: float,
            t_ox_p: float,
            w_n: float,
            w_p: float,
            h_fin_n: float,
            h_fin_p: float,
            t_fin_n: float,
            t_fin_p: float,
            l_n: float,
            l_p: float,
            c_l: float,
            vdd: float,
    ) -> float:
        # Oxide capacitances
        c_ox_n = (e_ox_n * VACUUM_PERMITTIVITY) / t_ox_n
        c_ox_p = (e_ox_p * VACUUM_PERMITTIVITY) / t_ox_p

        # Effective transistor widths
        if self.params["device type"] == "CMOS":
            w_eff_n = w_n
            w_eff_p = w_p
        else:  # for FinFET
            w_eff_n = 2 * h_fin_n + t_fin_n
            w_eff_p = 2 * h_fin_p + t_fin_p

        # Internal resistances
        beta_n = mu_n * (w_eff_n / l_n) * c_ox_n
        beta_p = mu_p * (w_eff_p / l_p) * c_ox_p
        r_n1 = 1 / (beta_n * (vdd - v_th_n_1))
        r_n2 = 1 / (beta_n * (vdd - v_th_n_2))
        r_p1 = 1 / (beta_p * (vdd + v_th_p_1))
        r_p2 = 1 / (beta_p * (vdd + v_th_p_2))

        # Internal/output capacitances
        # c_g ~= c_ox * w * l
        # c_s, c_d ~= 0.5 * c_g
        c_dn = 0.5 * c_ox_n * w_eff_n * l_n
        c_sp = c_dp = 0.5 * c_ox_p * w_p * l_p
        c_y = c_sp + c_dp
        c_out = c_l + 2 * c_dn + c_dp

        # Time constants
        tau_n = np.maximum(r_n1, r_n2) * c_out
        tau_p = (r_p1 + r_p2) * c_out + r_p1 * c_y
        scaling_factor = 20.47e12  # scales from ps to s & fits _X1 NanGate data

        return scaling_factor * (tau_n + tau_p) * np.log(2) / 2


class Inv(StdCell):
    def __init__(self):
        super().__init__(num_nmos=1, num_pmos=1)

    def prop_delay_eqn(
            self,
            v_th_n_1: float,
            v_th_p_1: float,
            mu_n: float,
            mu_p: float,
            e_ox_n: float,
            e_ox_p: float,
            t_ox_n: float,
            t_ox_p: float,
            w_n: float,
            w_p: float,
            h_fin_n: float,
            h_fin_p: float,
            t_fin_n: float,
            t_fin_p: float,
            l_n: float,
            l_p: float,
            c_l: float,
            vdd: float,
    ) -> float:
        # Oxide capacitances
        c_ox_n = (e_ox_n * VACUUM_PERMITTIVITY) / t_ox_n
        c_ox_p = (e_ox_p * VACUUM_PERMITTIVITY) / t_ox_p

        # Effective transistor widths
        if self.params["device type"] == "CMOS":
            w_eff_n = w_n
            w_eff_p = w_p
        else:  # for FinFET
            w_eff_n = 2 * h_fin_n + t_fin_n
            w_eff_p = 2 * h_fin_p + t_fin_p

        # Internal resistances
        beta_n = mu_n * (w_eff_n / l_n) * c_ox_n
        beta_p = mu_p * (w_eff_p / l_p) * c_ox_p
        r_n1 = 1 / (beta_n * (vdd - v_th_n_1))
        r_p1 = 1 / (beta_p * (vdd + v_th_p_1))

        # Internal/output capacitances
        # c_g ~= c_ox * w * l
        # c_s, c_d ~= 0.5 * c_g
        c_dn = 0.5 * c_ox_n * w_eff_n * l_n
        c_dp = 0.5 * c_ox_p * w_eff_p * l_p
        c_out = c_l + c_dn + c_dp

        # Time constants
        tau_n = r_n1 * c_out
        tau_p = r_p1 * c_out
        scaling_factor = 18.3e12  # scales from ps to s & fits _X1 NanGate data

        return scaling_factor * (tau_n + tau_p) * np.log(2) / 2


class Buf(StdCell):
    def __init__(self):
        super().__init__(num_nmos=2, num_pmos=2)

    def prop_delay_eqn(
            self,
            v_th_n_1: float,
            v_th_n_2: float,
            v_th_p_1: float,
            v_th_p_2: float,
            mu_n: float,
            mu_p: float,
            e_ox_n: float,
            e_ox_p: float,
            t_ox_n: float,
            t_ox_p: float,
            w_n: float,
            w_p: float,
            h_fin_n: float,
            h_fin_p: float,
            t_fin_n: float,
            t_fin_p: float,
            l_n: float,
            l_p: float,
            c_l: float,
            vdd: float,
    ) -> float:
        # Oxide capacitances
        c_ox_n = (e_ox_n * VACUUM_PERMITTIVITY) / t_ox_n
        c_ox_p = (e_ox_p * VACUUM_PERMITTIVITY) / t_ox_p

        # Effective transistor widths
        if self.params["device type"] == "CMOS":
            w_eff_n = w_n
            w_eff_p = w_p
        else:  # for FinFET
            w_eff_n = 2 * h_fin_n + t_fin_n
            w_eff_p = 2 * h_fin_p + t_fin_p

        # Internal resistances
        beta_n = mu_n * (w_eff_n / l_n) * c_ox_n
        beta_p = mu_p * (w_eff_p / l_p) * c_ox_p
        r_n1 = 1 / (beta_n * (vdd - v_th_n_1))
        r_n2 = 1 / (beta_n * (vdd - v_th_n_2))
        r_p1 = 1 / (beta_p * (vdd + v_th_p_1))
        r_p2 = 1 / (beta_p * (vdd + v_th_p_2))

        # Internal capacitances
        # c_g ~= c_ox * w * l
        # c_s, c_d ~= 0.5 * c_g
        c_gn = c_ox_n * w_eff_n * l_n
        c_gp = c_ox_p * w_eff_p * l_p
        c_dn = 0.5 * c_gn
        c_dp = 0.5 * c_gp

        # Output capacitances for each stage
        c_out1 = (c_gn + c_gp) + c_dn + c_dp
        c_out2 = c_l + c_dn + c_dp

        # Time constants for each stage
        tau_n1 = r_n1 * c_out1
        tau_p1 = r_p1 * c_out1
        tau_n2 = r_n2 * c_out2
        tau_p2 = r_p2 * c_out2

        # Propagation delays for each stage
        scaling_factor = 19.98e12  # scales from ps to s & fits _X1 NanGate data
        t_prop1 = scaling_factor * (tau_n1 + tau_p1) * np.log(2) / 2
        t_prop2 = scaling_factor * (tau_n2 + tau_p2) * np.log(2) / 2

        return t_prop1 + t_prop2


class And2(StdCell):
    def __init__(self):
        super().__init__(num_nmos=3, num_pmos=3)

    def prop_delay_eqn(
            self,
            v_th_n_1: float,
            v_th_n_2: float,
            v_th_n_3: float,
            v_th_p_1: float,
            v_th_p_2: float,
            v_th_p_3: float,
            mu_n: float,
            mu_p: float,
            e_ox_n: float,
            e_ox_p: float,
            t_ox_n: float,
            t_ox_p: float,
            w_n: float,
            w_p: float,
            h_fin_n: float,
            h_fin_p: float,
            t_fin_n: float,
            t_fin_p: float,
            l_n: float,
            l_p: float,
            c_l: float,
            vdd: float,
    ) -> float:
        # Oxide capacitances
        c_ox_n = (e_ox_n * VACUUM_PERMITTIVITY) / t_ox_n
        c_ox_p = (e_ox_p * VACUUM_PERMITTIVITY) / t_ox_p

        # Effective transistor widths
        if self.params["device type"] == "CMOS":
            w_eff_n = w_n
            w_eff_p = w_p
        else:  # for FinFET
            w_eff_n = 2 * h_fin_n + t_fin_n
            w_eff_p = 2 * h_fin_p + t_fin_p

        # Internal resistances
        beta_n = mu_n * (w_eff_n / l_n) * c_ox_n
        beta_p = mu_p * (w_eff_p / l_p) * c_ox_p
        r_n1 = 1 / (beta_n * (vdd - v_th_n_1))
        r_n2 = 1 / (beta_n * (vdd - v_th_n_2))
        r_n3 = 1 / (beta_n * (vdd - v_th_n_3))
        r_p1 = 1 / (beta_p * (vdd + v_th_p_1))
        r_p2 = 1 / (beta_p * (vdd + v_th_p_2))
        r_p3 = 1 / (beta_p * (vdd + v_th_p_3))

        # Internal capacitances
        # c_g ~= c_ox * w * l
        # c_s, c_d ~= 0.5 * c_g
        c_gn = c_ox_n * w_eff_n * l_n
        c_gp = c_ox_p * w_eff_p * l_p
        c_sn = c_dn = 0.5 * c_gn
        c_dp = 0.5 * c_gp
        c_x = c_sn + c_dn

        # Output capacitances for each stage
        c_out1 = (c_gn + c_gp) + c_dn + 2 * c_dp
        c_out2 = c_l + c_dn + c_dp

        # Time constants for each stage
        tau_n1 = (r_n1 + r_n2) * c_out1 + r_n2 * c_x
        tau_p1 = np.maximum(r_p1, r_p2) * c_out1
        tau_n2 = r_n3 * c_out2
        tau_p2 = r_p3 * c_out2

        # Propagation delays for each stage
        scaling_factor = 20.23e12  # scales from ps to s & fits _X1 NanGate data
        t_prop1 = scaling_factor * (tau_n1 + tau_p1) * np.log(2) / 2
        t_prop2 = scaling_factor * (tau_n2 + tau_p2) * np.log(2) / 2

        return t_prop1 + t_prop2


class Or2(StdCell):
    def __init__(self):
        super().__init__(num_nmos=3, num_pmos=3)

    def prop_delay_eqn(
            self,
            v_th_n_1: float,
            v_th_n_2: float,
            v_th_n_3: float,
            v_th_p_1: float,
            v_th_p_2: float,
            v_th_p_3: float,
            mu_n: float,
            mu_p: float,
            e_ox_n: float,
            e_ox_p: float,
            t_ox_n: float,
            t_ox_p: float,
            w_n: float,
            w_p: float,
            h_fin_n: float,
            h_fin_p: float,
            t_fin_n: float,
            t_fin_p: float,
            l_n: float,
            l_p: float,
            c_l: float,
            vdd: float,
    ) -> float:
        # Oxide capacitances
        c_ox_n = (e_ox_n * VACUUM_PERMITTIVITY) / t_ox_n
        c_ox_p = (e_ox_p * VACUUM_PERMITTIVITY) / t_ox_p

        # Effective transistor widths
        if self.params["device type"] == "CMOS":
            w_eff_n = w_n
            w_eff_p = w_p
        else:  # for FinFET
            w_eff_n = 2 * h_fin_n + t_fin_n
            w_eff_p = 2 * h_fin_p + t_fin_p

        # Internal resistances
        beta_n = mu_n * (w_eff_n / l_n) * c_ox_n
        beta_p = mu_p * (w_eff_p / l_p) * c_ox_p
        r_n1 = 1 / (beta_n * (vdd - v_th_n_1))
        r_n2 = 1 / (beta_n * (vdd - v_th_n_2))
        r_n3 = 1 / (beta_n * (vdd - v_th_n_3))
        r_p1 = 1 / (beta_p * (vdd + v_th_p_1))
        r_p2 = 1 / (beta_p * (vdd + v_th_p_2))
        r_p3 = 1 / (beta_p * (vdd + v_th_p_3))

        # Internal capacitances
        # c_g ~= c_ox * w * l
        # c_s, c_d ~= 0.5 * c_g
        c_gn = c_ox_n * w_eff_n * l_n
        c_gp = c_ox_p * w_eff_p * l_p
        c_dn = 0.5 * c_gn
        c_sp = c_dp = 0.5 * c_gp
        c_y = c_sp + c_dp

        # Output capacitances for each stage
        c_out1 = (c_gn + c_gp) + 2 * c_dn + c_dp
        c_out2 = c_l + c_dn + c_dp

        # Time constants for each stage
        tau_n1 = np.maximum(r_n1, r_n2) * c_out1
        tau_p1 = (r_p1 + r_p2) * c_out1 + r_p1 * c_y
        tau_n2 = r_n3 * c_out2
        tau_p2 = r_p3 * c_out2

        # Propagation delays for each stage
        scaling_factor = 20.75e12  # scales from ps to s & fits _X1 NanGate data
        t_prop1 = scaling_factor * (tau_n1 + tau_p1) * np.log(2) / 2
        t_prop2 = scaling_factor * (tau_n2 + tau_p2) * np.log(2) / 2

        return t_prop1 + t_prop2


class Xor2(StdCell):
    def __init__(self):
        super().__init__(num_nmos=5, num_pmos=5)

    def prop_delay_eqn(
            self,
            v_th_n_1: float,
            v_th_n_2: float,
            v_th_n_3: float,
            v_th_n_4: float,
            v_th_n_5: float,
            v_th_p_1: float,
            v_th_p_2: float,
            v_th_p_3: float,
            v_th_p_4: float,
            v_th_p_5: float,
            mu_n: float,
            mu_p: float,
            e_ox_n: float,
            e_ox_p: float,
            t_ox_n: float,
            t_ox_p: float,
            w_n: float,
            w_p: float,
            h_fin_n: float,
            h_fin_p: float,
            t_fin_n: float,
            t_fin_p: float,
            l_n: float,
            l_p: float,
            c_l: float,
            vdd: float,
    ) -> float:
        # Oxide capacitances
        c_ox_n = (e_ox_n * VACUUM_PERMITTIVITY) / t_ox_n
        c_ox_p = (e_ox_p * VACUUM_PERMITTIVITY) / t_ox_p

        # Effective transistor widths
        if self.params["device type"] == "CMOS":
            w_eff_n = w_n
            w_eff_p = w_p
        else:  # for FinFET
            w_eff_n = 2 * h_fin_n + t_fin_n
            w_eff_p = 2 * h_fin_p + t_fin_p

        # Internal resistances
        beta_n = mu_n * (w_eff_n / l_n) * c_ox_n
        beta_p = mu_p * (w_eff_p / l_p) * c_ox_p
        r_n1 = 1 / (beta_n * (vdd - v_th_n_1))
        r_n2 = 1 / (beta_n * (vdd - v_th_n_2))
        r_n3 = 1 / (beta_n * (vdd - v_th_n_3))
        r_n4 = 1 / (beta_n * (vdd - v_th_n_4))
        r_n5 = 1 / (beta_n * (vdd - v_th_n_5))
        r_p1 = 1 / (beta_p * (vdd + v_th_p_1))
        r_p2 = 1 / (beta_p * (vdd + v_th_p_2))
        r_p3 = 1 / (beta_p * (vdd + v_th_p_3))
        r_p4 = 1 / (beta_p * (vdd + v_th_p_4))
        r_p5 = 1 / (beta_p * (vdd + v_th_p_5))

        # Internal capacitances
        # c_g ~= c_ox * w * l
        # c_s, c_d ~= 0.5 * c_g
        c_gn = c_ox_n * w_n * l_n
        c_gp = c_ox_p * w_p * l_p
        c_sn = c_dn = 0.5 * c_gn
        c_sp = c_dp = 0.5 * c_gp
        c_y = c_sp + c_dp
        c_x_fall = c_sn + c_dn
        c_x_rise = c_sp + c_dp

        # Output capacitances for each stage
        c_out1 = (c_gn + c_gp) + 2 * c_dn + c_dp
        c_out2 = c_l + 2 * (c_dn + c_dp)

        # Time constants for each stage
        tau_n1 = np.maximum(r_n1, r_n2) * c_out1
        tau_p1 = (r_p1 + r_p2) * c_out1 + r_p1 * c_y
        tau_n2 = np.maximum(r_n3 * c_out2,
                            (r_n4 + r_n5) * c_out2 + r_n5 * c_x_fall)
        tau_p2 = (r_p3 + np.maximum(r_p4, r_p5)) * c_out2 + r_p3 * c_x_rise

        # Propagation delays for each stage
        scaling_factor = 16.55e12  # scales from ps to s & fits _X1 NanGate data
        t_prop1 = scaling_factor * (tau_n1 + tau_p1) * np.log(2) / 2
        t_prop2 = scaling_factor * (tau_n2 + tau_p2) * np.log(2) / 2

        return t_prop1 + t_prop2


class Xnor2(StdCell):
    def __init__(self):
        super().__init__(num_nmos=5, num_pmos=5)

    def prop_delay_eqn(
            self,
            v_th_n_1: float,
            v_th_n_2: float,
            v_th_n_3: float,
            v_th_n_4: float,
            v_th_n_5: float,
            v_th_p_1: float,
            v_th_p_2: float,
            v_th_p_3: float,
            v_th_p_4: float,
            v_th_p_5: float,
            mu_n: float,
            mu_p: float,
            e_ox_n: float,
            e_ox_p: float,
            t_ox_n: float,
            t_ox_p: float,
            w_n: float,
            w_p: float,
            h_fin_n: float,
            h_fin_p: float,
            t_fin_n: float,
            t_fin_p: float,
            l_n: float,
            l_p: float,
            c_l: float,
            vdd: float,
    ) -> float:
        # Oxide capacitances
        c_ox_n = (e_ox_n * VACUUM_PERMITTIVITY) / t_ox_n
        c_ox_p = (e_ox_p * VACUUM_PERMITTIVITY) / t_ox_p

        # Effective transistor widths
        if self.params["device type"] == "CMOS":
            w_eff_n = w_n
            w_eff_p = w_p
        else:  # for FinFET
            w_eff_n = 2 * h_fin_n + t_fin_n
            w_eff_p = 2 * h_fin_p + t_fin_p

        # Internal resistances
        beta_n = mu_n * (w_eff_n / l_n) * c_ox_n
        beta_p = mu_p * (w_eff_p / l_p) * c_ox_p
        r_n1 = 1 / (beta_n * (vdd - v_th_n_1))
        r_n2 = 1 / (beta_n * (vdd - v_th_n_2))
        r_n3 = 1 / (beta_n * (vdd - v_th_n_3))
        r_n4 = 1 / (beta_n * (vdd - v_th_n_4))
        r_n5 = 1 / (beta_n * (vdd - v_th_n_5))
        r_p1 = 1 / (beta_p * (vdd + v_th_p_1))
        r_p2 = 1 / (beta_p * (vdd + v_th_p_2))
        r_p3 = 1 / (beta_p * (vdd + v_th_p_3))
        r_p4 = 1 / (beta_p * (vdd + v_th_p_4))
        r_p5 = 1 / (beta_p * (vdd + v_th_p_5))

        # Internal capacitances
        # c_g ~= c_ox * w * l
        # c_s, c_d ~= 0.5 * c_g
        c_gn = c_ox_n * w_eff_n * l_n
        c_gp = c_ox_p * w_eff_p * l_p
        c_sn = c_dn = 0.5 * c_gn
        c_sp = c_dp = 0.5 * c_gp
        c_x = c_sn + c_dn
        c_y_fall = c_sn + c_dn
        c_y_rise = c_sp + c_dp

        # Output capacitances for each stage
        c_out1 = (c_gn + c_gp) + c_dn + 2 * c_dp
        c_out2 = c_l + 2 * (c_dn + c_dp)

        # Time constants for each stage
        tau_n1 = (r_n1 + r_n2) * c_out1 + r_n2 * c_x
        tau_p1 = np.maximum(r_p1, r_p2) * c_out1
        tau_n2 = (r_n5 + np.maximum(r_n3, r_n4)) * c_out2 + r_n5 * c_y_fall
        tau_p2 = np.maximum(r_p3 * c_out2,
                            (r_p4 + r_p5) * c_out2 + r_p4 * c_y_rise)

        # Propagation delays for each stage
        scaling_factor = 17.19e12  # scales from ps to s & fits _X1 NanGate data
        t_prop1 = scaling_factor * (tau_n1 + tau_p1) * np.log(2) / 2
        t_prop2 = scaling_factor * (tau_n2 + tau_p2) * np.log(2) / 2

        return t_prop1 + t_prop2
