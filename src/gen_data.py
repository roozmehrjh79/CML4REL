import time as t
import numpy as np
import pandas as pd
from typing import Dict
from sys import argv
from getopt import getopt
from std_cells import *
from tech_nodes import *
from utils import days_to_years


def gen_simulated_data(
    cell_type: str,
    tech_node: str,
    vdd_stress2idle_ratio_list: list[float],
    input_sig_prob_list: list[float],
    temp_stress_list: list[float],
    c_load_type: str,
    c_load_list: list[float],
    temp_idle: float,
    num_devices: int,
    p_var: float,
    t_stress: int,
    export_dir: str = "./data/sim.csv",
):
    # Set target cell
    match cell_type:
        case "NAND2":
            target_cell = Nand2()
        case "NOR2":
            target_cell = Nor2()
        case "AND2":
            target_cell = And2()
        case "OR2":
            target_cell = Or2()
        case "INV":
            target_cell = Inv()
        case "BUF":
            target_cell = Buf()
        case "XOR":
            target_cell = Xor2()
        case "XNOR":
            target_cell = Xnor2()
        case _:
            target_cell = Nand2()

    # Set target technology node
    match tech_node:
        case "45_ss":
            target_node = NANGATE_45NM_SS_VTL
        case "45_tt":
            target_node = NANGATE_45NM_TT_VTL
        case "45_ff":
            target_node = NANGATE_45NM_FF_VTL
        case "7_ss":
            target_node = ASAP_7NM_SS_LVT
        case "7_tt":
            target_node = ASAP_7NM_TT_LVT
        case "7_ff":
            target_node = ASAP_7NM_FF_LVT
        case "15":
            target_node = FREEPDK_15NM
        case _:
            target_node = NANGATE_45NM_TT_VTL

    # Set technology-specific parameters
    target_cell.set_params(
        param_type="device type", param_subtype=None, params=target_node["device type"]
    )
    target_cell.set_params(
        param_type="c_load type", param_subtype=None, params=c_load_type
    )
    target_cell.set_params(
        param_type="n-channel specs",
        param_subtype="process",
        params=target_node["n-channel specs"]["process"],
    )
    target_cell.set_params(
        param_type="n-channel specs",
        param_subtype="hci",
        params=target_node["n-channel specs"]["hci"],
    )
    target_cell.set_params(
        param_type="n-channel specs",
        param_subtype="bti",
        params=target_node["n-channel specs"]["bti"],
    )
    target_cell.set_params(
        param_type="p-channel specs",
        param_subtype="process",
        params=target_node["p-channel specs"]["process"],
    )
    target_cell.set_params(
        param_type="p-channel specs",
        param_subtype="hci",
        params=target_node["p-channel specs"]["hci"],
    )
    target_cell.set_params(
        param_type="p-channel specs",
        param_subtype="bti",
        params=target_node["p-channel specs"]["bti"],
    )

    # Partially set operational specs
    op_specs_fixed = {
        "vdd_idle": target_node["operational"]["vdd"],
        "temp_idle": temp_idle,
    }
    target_cell.set_params(
        param_type="operational", param_subtype=None, params=op_specs_fixed
    )

    # Set up dataframe to store simulated data
    schema = {
        "propagation delay": "float64",
        "device id": "int64",
        "n_1 threshold voltage": "float64",
        "p_1 threshold voltage": "float64",
        "average w_l ratio": "float64",
        "load capacitance": "float64",
        "input signal probability": "float64",
        "stress to idle vdd ratio": "float64",
        "stress temperature": "float64",
        "stress time": "int64",
    }
    df = pd.DataFrame(columns=schema.keys()).astype(schema)

    # Get total number of simulations
    num_sims = (
        len(input_sig_prob_list)
        * len(vdd_stress2idle_ratio_list)
        * len(temp_stress_list)
    )
    if c_load_type == "deterministic":
        c_load_min = c_load_max = 0
        num_sims *= len(c_load_list)
    else:  # stochastic
        c_load_min = c_load_list[0]
        c_load_max = c_load_list[1]
        c_load_list = [0.0]  # not needed

    # Create list of environmental conditions from input parameters
    env_cond_list: list[Dict[str, float]] = []
    for c_load in c_load_list:
        for input_sig_prob in input_sig_prob_list:
            for vdd_stress2idle_ratio in vdd_stress2idle_ratio_list:
                for temp_stress in temp_stress_list:
                    env_cond = {
                        "vdd_stress": target_node["operational"]["vdd"]
                        * vdd_stress2idle_ratio,
                        "workload": input_sig_prob,
                        "temp_stress": temp_stress,
                        "c_load": c_load,
                        "c_load_min": c_load_min,
                        "c_load_max": c_load_max,
                    }
                    env_cond_list.append(env_cond)
    num_sims = len(env_cond_list)

    # Repeat single-run simulation throughout all environmental conditions
    for sim_idx in range(num_sims):
        # Set the rest of operating conditions
        op_specs_variable = env_cond_list[sim_idx]
        target_cell.set_params(
            param_type="operational",
            param_subtype=None,
            params=op_specs_variable,
        )
        target_cell.validate_params()

        # Set device model for Gerabaldi
        target_cell.configure_dev_model(p_var=p_var)

        # Set workload & simulate
        target_cell.configure_workload(num_devices=num_devices, t_end=t_stress)
        print(f"\nRunning simulation {sim_idx + 1} of {num_sims}...")
        sim_results = target_cell.simulate_degradation().measurements

        # Temporary dataframe to reorganize simulated data
        num_df_rows = (t_stress + 1) * num_devices
        df_tmp = pd.DataFrame(index=np.arange(num_df_rows), columns=schema.keys())
        # df_tmp = sim_results.loc[offset:, ["measured", "device #", "time"]]

        # Assign empty cells
        df_tmp["input signal probability"] = op_specs_variable["workload"]
        df_tmp["stress to idle vdd ratio"] = round(op_specs_variable["vdd_stress"] / op_specs_fixed["vdd_idle"], 2)
        df_tmp["stress temperature"] = op_specs_variable["temp_stress"]

        # Get W / L ratios for each device
        w_l_ratios = [sim_results.loc[d, "measured"] for d in range(num_devices)]

        # Get load capacitance for each device
        c_loads = [
            sim_results.loc[num_devices + d, "measured"] for d in range(num_devices)
        ]

        # Fill in the rest of the temporary dataframe
        offset = num_devices * 2
        i = j = 0
        for _ in range(t_stress + 1):
            for d in range(num_devices):
                df_tmp.loc[i, "average w_l ratio"] = w_l_ratios[d % num_devices]
                df_tmp.loc[i, "load capacitance"] = c_loads[d % num_devices]
                df_tmp.loc[i, "n_1 threshold voltage"] = sim_results.loc[
                    j + offset, "measured"
                ]
                df_tmp.loc[i, "device id"] = sim_results.loc[j + offset, "device #"]
                df_tmp.loc[i, "stress time"] = days_to_years(
                    sim_results.loc[j + offset, "time"]
                )
                i += 1
                j += 1

            i -= num_devices

            for d in range(num_devices):
                df_tmp.loc[i, "p_1 threshold voltage"] = sim_results.loc[
                    j + offset, "measured"
                ]
                i += 1
                j += 1

            i -= num_devices

            for d in range(num_devices):
                df_tmp.loc[i, "propagation delay"] = sim_results.loc[
                    j + offset, "measured"
                ]
                i += 1
                j += 1

        # Reset dataframe indexing
        df_tmp.index = np.arange(len(df_tmp))

        # Concatenate temporary dataframe to main dataframe
        df = pd.concat([df, df_tmp])

        # Increment current simulation index
        sim_idx += 1

    # Export finalized dataframe to CSV format
    df.to_csv(export_dir, index=False)


################################################################################
### Main program
################################################################################
def main(argv):
    # Default values
    cell_type = "NAND2"
    tech_node = "45_tt"
    DEBUG = False
    GEN_TRAIN_DATA = False
    GEN_TEST_DATA = False

    # Fetch input argument(s)
    opts, _ = getopt(argv, "c:n:", ["cell=", "node=", "debug", "train", "test"])
    for opt, arg in opts:
        if opt in ("-c", "--cell"):
            cell_type = arg
        elif opt in ("-n", "--node"):
            tech_node = arg
        elif opt == "--debug":
            DEBUG = True
        elif opt == "--train":
            GEN_TRAIN_DATA = True
        elif opt == "--test":
            GEN_TEST_DATA = True

    ############################################################################
    ### Training
    ############################################################################
    if GEN_TRAIN_DATA:
        # Define sets of operational conditions
        NUM_DEVICES_TRAIN = 10
        C_LOAD_TYPE_TRAIN = "deterministic"
        if not DEBUG:
            VDD_RATIO_LIST_TRAIN = [
                0.9,
                1.0,
                1.1,
            ]
            INPUT_SIG_PROB_LIST_TRAIN = [
                0.0,
                0.1,
                0.2,
                0.3,
                0.4,
                0.5,
                0.6,
                0.7,
                0.8,
                0.9,
                1.0,
            ]
            TEMP_STRESS_LIST_TRAIN = [
                -20,
                -10,
                0,
                10,
                20,
                30,
                40,
                50,
                60,
                70,
                80,
                90,
                100,
                110,
                120,
            ]
            if C_LOAD_TYPE_TRAIN == "deterministic":
                C_LOAD_LIST_TRAIN = [0.1e-15, 0.5e-15, 1e-15, 3e-15, 10e-15, 25e-15]
            else:
                C_LOAD_LIST_TRAIN = [0.1e-15, 20e-15]
        else:
            # DEBUG ONLY
            VDD_RATIO_LIST_TRAIN = [1.1]
            INPUT_SIG_PROB_LIST_TRAIN = [1.0]
            TEMP_STRESS_LIST_TRAIN = [0.0, 120.0]
            if C_LOAD_TYPE_TRAIN == "deterministic":
                C_LOAD_LIST_TRAIN = [50e-15]
            else:
                C_LOAD_LIST_TRAIN = [0.1e-15, 20e-15]

        # Generate simulated data for training
        file_name = f"./data/simulated/train/{cell_type}-node-{tech_node}-TRAIN-pvar-0.1.csv"

        num_train_sims = (
            len(VDD_RATIO_LIST_TRAIN)
            * len(INPUT_SIG_PROB_LIST_TRAIN)
            * len(TEMP_STRESS_LIST_TRAIN)
        )
        if C_LOAD_TYPE_TRAIN == "deterministic":
            num_train_sims *= len(C_LOAD_LIST_TRAIN)

        if DEBUG:
            print("*** Debug mode enabled ***\n")

        print(
            f"\nGenerating training data for cell {cell_type} at technology node {tech_node}..."
        )
        start_time = t.time()
        gen_simulated_data(
            cell_type=cell_type,
            tech_node=tech_node,
            vdd_stress2idle_ratio_list=VDD_RATIO_LIST_TRAIN,
            input_sig_prob_list=INPUT_SIG_PROB_LIST_TRAIN,
            temp_stress_list=TEMP_STRESS_LIST_TRAIN,
            c_load_type=C_LOAD_TYPE_TRAIN,
            c_load_list=C_LOAD_LIST_TRAIN,
            temp_idle=30,
            num_devices=NUM_DEVICES_TRAIN,
            p_var=0.1,
            t_stress=10,
            export_dir=file_name,
        )
        end_time = t.time()
        elapsed_time = end_time - start_time
        print("Successfully generated training data!")

        # Write statistics to file
        with open(
            f"./data/simulated/train/{cell_type}-node-{tech_node}-TRAIN-pvar-0.1.txt", "w"
        ) as f:
            f.write(f"Total simulation time: {elapsed_time:.2f} (s)\n")
            f.write(
                f"Avg. simulation time per env. condition: {elapsed_time / num_train_sims:.2f} (s)\n"
            )

    ############################################################################
    ### Testing
    ############################################################################
    if GEN_TEST_DATA:
        # Define sets of operational conditions
        NUM_DEVICES_TEST = 10
        C_LOAD_TYPE_TEST = "deterministic"
        if not DEBUG:
            VDD_RATIO_LIST_TEST = [0.9, 1.0, 1.1]
            INPUT_SIG_PROB_LIST_TEST = [0.1, 0.5, 1.0]
            TEMP_STRESS_LIST_TEST = [-40, 30.0, 60.0, 125.0]
            C_LOAD_LIST_TEST = [0.1e-15, 5e-15, 25e-15, 50e-15]
        else:
            # DEBUG ONLY
            VDD_RATIO_LIST_TEST = [1.1]
            INPUT_SIG_PROB_LIST_TEST = [1.0]
            TEMP_STRESS_LIST_TEST = [120.0]
            C_LOAD_LIST_TEST = [20e-15]

        # Generate simulated data
        print(
            f"\nGenerating test data for cell {cell_type} at technology node {tech_node}..."
        )
        # 1. Same process, different process variations
        file_name = f"./data/simulated/test/{cell_type}-node-{tech_node}-TEST-pvar-0.2.csv"
        gen_simulated_data(
            cell_type=cell_type,
            tech_node=tech_node,
            vdd_stress2idle_ratio_list=VDD_RATIO_LIST_TEST,
            input_sig_prob_list=INPUT_SIG_PROB_LIST_TEST,
            temp_stress_list=TEMP_STRESS_LIST_TEST,
            c_load_type=C_LOAD_TYPE_TEST,
            c_load_list=C_LOAD_LIST_TEST,
            temp_idle=30,
            num_devices=NUM_DEVICES_TEST,
            p_var=0.2,
            t_stress=15,
            export_dir=file_name,
        )

        # 2. Same process, different corners
        tech_nodes = ["45_ss", "45_ff"]
        for tech_node in tech_nodes:
            file_name = f"./data/simulated/test/{cell_type}-node-{tech_node}-TEST-pvar-0.1.csv"
            gen_simulated_data(
                cell_type=cell_type,
                tech_node=tech_node,
                vdd_stress2idle_ratio_list=VDD_RATIO_LIST_TEST,
                input_sig_prob_list=INPUT_SIG_PROB_LIST_TEST,
                temp_stress_list=TEMP_STRESS_LIST_TEST,
                c_load_type=C_LOAD_TYPE_TEST,
                c_load_list=C_LOAD_LIST_TEST,
                temp_idle=30,
                num_devices=NUM_DEVICES_TEST,
                p_var=0.1,
                t_stress=15,
                export_dir=file_name,
            )

        # 3. Different processes
        tech_nodes = ["7_tt", "15"]
        for tech_node in tech_nodes:
            file_name = f"./data/simulated/test/{cell_type}-node-{tech_node}-TEST-pvar-0.1.csv"
            gen_simulated_data(
                cell_type=cell_type,
                tech_node=tech_node,
                vdd_stress2idle_ratio_list=VDD_RATIO_LIST_TEST,
                input_sig_prob_list=INPUT_SIG_PROB_LIST_TEST,
                temp_stress_list=TEMP_STRESS_LIST_TEST,
                c_load_type=C_LOAD_TYPE_TEST,
                c_load_list=C_LOAD_LIST_TEST,
                temp_idle=30,
                num_devices=NUM_DEVICES_TEST,
                p_var=0.1,
                t_stress=15,
                export_dir=file_name,
            )


################################################################################
### Running the program from command line
################################################################################
if __name__ == "__main__":
    main(sys.argv[1:])
