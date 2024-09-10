# Copyright (c) 2024 Roozmehr Jalilian
# SPDX-License-Identifier: Apache-2.0
# 2-input NAND gate propagation delay model for Gerabaldi

import os
import sys
import numpy as np
import pandas as pd

from ..gerabaldi.gerabaldi.models import *
from ..gerabaldi.gerabaldi.helpers import _on_demand_import

################################################################################
# 1. Device parameters
################################################################################
V_TH0_N, V_TH0_P = 0.297, -0.2771
MU_N, MU_P = 0.046, 0.02
W_N, W_P = 0.415e-6, 0.63e-6
L_N, L_P = 0.05e-6, 0.05e-6
T_OX_N, T_OX_P = 1.1e-9, 1.22e-9
E_OX = 3.9 * 8.854e-12

# Derived parameters
c_ox_n, c_ox_p = E_OX / T_OX_N, E_OX / T_OX_P

################################################################################
# 2. Circuit parameters
################################################################################
V_DD = 0.0
C_OUT = 0.0

################################################################################
# 3. Physical device model
################################################################################
# Degradation model(s)
# TODO

# RC delay model
# TODO

# Propagation delay equation
# TODO

################################################################################
# 4. Simulation-ready device model
################################################################################
# TODO