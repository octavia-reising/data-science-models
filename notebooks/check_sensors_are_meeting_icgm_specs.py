import os
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tidepool_data_science_models.models.icgm_sensor_generator import iCGMSensorGenerator

# Constants
BIAS_DRIFT_TYPE: str = "none"
BATCH_TRAINING_SIZE: int = 30
DATA_PATH: str = os.path.join("..", ".data", "processed")
SCENARIO_FOLDER_NAME: str = "icgm-sensitivity-analysis-scenarios-2020-07-10-nogit"
SCENARIO_FILES_PATH: str = os.path.join(DATA_PATH, SCENARIO_FOLDER_NAME)
SAVE_PERCENT_PASS_PATH: str = os.path.join(
    DATA_PATH,
    "icgm_special_controls_checks_batch_size_" + str(BATCH_TRAINING_SIZE)
    + "_mean_shift_ideal_sensor_only_scenarios_with_ok_rate_not_passing_sc"
)
SAVE_ACCURACY_TABLES_PATH: str = os.path.join(
    SAVE_PERCENT_PASS_PATH, "accuracy-tables-" + SCENARIO_FOLDER_NAME
)
SAVE_RATES_CHANGE_TABLES_PATH: str = os.path.join(
    DATA_PATH, "rates-change-tables-" + SCENARIO_FOLDER_NAME
)


def ensure_directories_exist(paths: List[str]) -> None:
    """Create directories if they do not exist."""
    for path in paths:
        if not os.path.exists(path):
            print("making directory " + path + "...")
            os.makedirs(path)


def get_scenario_files(batch_size: int) -> List[str]:
    """Return sorted list of scenario filenames to process."""
    if batch_size >= 30:
        csv_path: str = os.path.join(
            "..", ".data", "processed",
            "scenarios-not-passing-sc-summary_rates_change_"
            "icgm-sensitivity-analysis-scenarios-2020-07-10-nogit.csv"
        )
        scenarios_not_passing_df: pd.DataFrame = pd.read_csv(csv_path)
        files: List[str] = scenarios_not_passing_df[
            scenarios_not_passing_df["invalid_rate_change_flag"] == 0
        ]["training_scenario_filename"].unique().tolist()
        print(len(files))
        print(files)
    else:
        files = os.listdir(SCENARIO_FILES_PATH)
    files.sort()
    return files


def process_single_scenario(
    filename: str,
    batch_size: int,
    bias_drift: str,
    percent_pass_df: pd.DataFrame,
    special_controls_not_passed_df: pd.DataFrame,
    icgm_sensor_results_df: pd.DataFrame,
) -> None:
    """Process one scenario file and update result DataFrames."""
    if not filename.endswith(".csv"):
        return

    print(f"{percent_pass_df.shape[0]} {filename}")
    df: pd.DataFrame = pd.read_csv(os.path.join(SCENARIO_FILES_PATH, filename))

    true_bg_trace: np.ndarray = (
        df.iloc[50, 2:].astype(float).apply(lambda x: x - 20).values
    )
    print(true_bg_trace)

    sensor_generator: iCGMSensorGenerator = iCGMSensorGenerator(
        batch_training_size=batch_size,
        max_number_of_spurious_events_per_10_days=0,
        bias_drift_type=bias_drift,
        verbose=True,
    )
    sensor_generator.fit(true_bg_trace)
    print(sensor_generator.batch_sensor_brute_search_results)

    percent_pass: float = sensor_generator.percent_pass
    print("Percent Pass: " + str(percent_pass))
    percent_pass_df.loc[len(percent_pass_df)] = {
        'training_scenario_filename': filename,
        'percent_pass': percent_pass,
    }

    accuracy_table_df: pd.DataFrame = pd.DataFrame(
        sensor_generator.icgm_special_controls_accuracy_table
    )
    print("Accuracy Table")
    print(accuracy_table_df)
    accuracy_table_df.to_csv(
        path_or_buf=os.path.join(
            SAVE_ACCURACY_TABLES_PATH, "accuracy_table_" + filename
        ),
        index=True,
    )

    values_to_add: Dict[str, Any] = {'training_scenario_filename': filename}
    for special_control in accuracy_table_df.index:
        values_to_add[special_control] = (
            accuracy_table_df['icgmSensorResults'][special_control]
        )
    icgm_sensor_results_df.loc[len(icgm_sensor_results_df)] = values_to_add

    if percent_pass != 100:
        condition: pd.Series = (
            (accuracy_table_df['icgmSensorResults']
             < accuracy_table_df['icgmSpecialControls'])
            | accuracy_table_df['icgmSensorResults'].isnull()
        )
        accuracy_table_subset_df: pd.DataFrame = accuracy_table_df[condition]
        for special_control in accuracy_table_subset_df.index:
            special_controls_not_passed_df.loc[
                len(special_controls_not_passed_df)
            ] = {
                'training_scenario_filename': filename,
                'percent_pass_overall': percent_pass,
                'special_control_not_passed': special_control,
                'icgmSpecialControls': (
                    accuracy_table_subset_df['icgmSpecialControls'][special_control]
                ),
                'nPairs': (
                    accuracy_table_subset_df['nPairs'][special_control]
                ),
                'nPairs_divided_by_batch_size': (
                    accuracy_table_subset_df['nPairs'][special_control]
                    / batch_size
                ),
                'icgmSensorResults': (
                    accuracy_table_subset_df['icgmSensorResults'][special_control]
                ),
            }


def save_results(
    percent_pass_df: pd.DataFrame,
    special_controls_not_passed_df: pd.DataFrame,
    icgm_sensor_results_df: pd.DataFrame,
) -> None:
    """Save all result DataFrames to CSV."""
    percent_pass_df.to_csv(
        path_or_buf=os.path.join(
            SAVE_PERCENT_PASS_PATH,
            "percent_pass_per_scenario_" + SCENARIO_FOLDER_NAME + ".csv",
        ),
        index=True,
    )
    special_controls_not_passed_df.to_csv(
        path_or_buf=os.path.join(
            SAVE_PERCENT_PASS_PATH,
            "special_controls_not_passed_" + SCENARIO_FOLDER_NAME + ".csv",
        ),
        index=False,
    )
    icgm_sensor_results_df.to_csv(
        path_or_buf=os.path.join(
            SAVE_PERCENT_PASS_PATH,
            "icgm_sensor_results_all_" + SCENARIO_FOLDER_NAME + ".csv",
        ),
        index=False,
    )


def process_additional_scenarios() -> None:
    """Process the hardcoded scenario files at the end of the script."""
    scenario_files: List[str] = [
        "train_c69a10e993c0452f04f80f5d3dd58ebac53b1448be3ba8cb2f2a1b9d341051bf.csv_condition1.csv",
    ]
    for filename in scenario_files:
        if not filename.endswith(".csv"):
            continue
        print(filename)
        df: pd.DataFrame = pd.read_csv(os.path.join(SCENARIO_FILES_PATH, filename))
        time: np.ndarray = df.iloc[40, 2:].astype(float).values
        true_bg_trace: np.ndarray = df.iloc[50, 2:].astype(float).values
        d: Dict[str, np.ndarray] = {
            'true_bg': true_bg_trace[2:],
            'cgm': true_bg_trace[:-2]
        }
        traces_df: pd.DataFrame = pd.DataFrame(data=d)
        print(traces_df)
        traces_df.to_csv(
            path_or_buf=os.path.join(DATA_PATH, "test-" + filename),
            index=False,
        )
        plt.plot(
            traces_df.index.values,
            traces_df["true_bg"],
            'r--',
            traces_df.index.values,
            traces_df["cgm"],
            'g--',
        )
        plt.show()


def main() -> None:
    """Main entry point for the compliance refactored script."""
    ensure_directories_exist([
        SAVE_PERCENT_PASS_PATH,
        SAVE_ACCURACY_TABLES_PATH,
        SAVE_RATES_CHANGE_TABLES_PATH,
    ])

    percent_pass_df: pd.DataFrame = pd.DataFrame(
        columns=['training_scenario_filename', 'percent_pass']
    )
    special_controls_not_passed_df: pd.DataFrame = pd.DataFrame(
        columns=[
            'training_scenario_filename', 'percent_pass_overall',
            'special_control_not_passed', 'icgmSpecialControls',
            'nPairs', 'icgmSensorResults',
        ]
    )
    icgm_sensor_results_df: pd.DataFrame = pd.DataFrame(
        columns=[
            'training_scenario_filename', 'A', 'B', 'C', 'D', 'E',
            'F', 'G', 'H', 'I', 'J', 'K',
        ]
    )

    files: List[str] = get_scenario_files(BATCH_TRAINING_SIZE)
    for filename in files:
        process_single_scenario(
            filename,
            BATCH_TRAINING_SIZE,
            BIAS_DRIFT_TYPE,
            percent_pass_df,
            special_controls_not_passed_df,
            icgm_sensor_results_df,
        )

    save_results(percent_pass_df, special_controls_not_passed_df, icgm_sensor_results_df)
    process_additional_scenarios()


if __name__ == "__main__":
    main()