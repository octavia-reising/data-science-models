#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Refactored version of icgm_simulator_old for IEC 62304 compliance.
Enforces strict type hints, PEP8 style, and cyclomatic complexity <= 5 per function.
"""

from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from scipy.optimize import brute, fmin

import tidepool_data_science_models.models.icgm_sensor_functions_OLD as sf


def _get_delay(use_g6_accuracy_in_loss: bool) -> int:
    """Return delay based on accuracy flag."""
    if use_g6_accuracy_in_loss:
        return 5
    return 10


def _create_default_trace(
    random_seed: int,
) -> Tuple[np.ndarray, pd.DataFrame, str]:
    """Create a default 48-hour sinusoid true BG trace."""
    true_df, true_df_inputs = sf.create_dataset(
        kind="sine",
        N=288 * 2,
        min_value=40,
        max_value=400,
        time_interval=5,
        flat_value=np.nan,
        oscillations=2,
        random_seed=random_seed,
    )
    true_bg_trace = np.array(true_df["value"])
    true_dataset_name = "48hours-sinusoid"
    return true_bg_trace, true_df_inputs, true_dataset_name


def _build_true_df_inputs(
    true_bg_trace: np.ndarray,
    true_dataset_name: str,
) -> pd.DataFrame:
    """Build DataFrame with true trace metadata."""
    input_names = [
        "TRUE.kind",
        "TRUE.N",
        "TRUE.min_value",
        "TRUE.max_value",
        "TRUE.time_interval",
    ]
    data = [
        true_dataset_name,
        len(true_bg_trace),
        np.min(true_bg_trace),
        np.max(true_bg_trace),
        5,
    ]
    return pd.DataFrame(
        data,
        columns=["icgmSensorResults"],
        index=input_names,
    )


def _run_brute_optimization(
    true_bg_trace: np.ndarray,
    special_controls_thresholds: List[float],
    n_sensors: int,
    bias_type: str,
    bias_drift_type: str,
    delay: int,
    random_seed: int,
    verbose: bool,
    use_g6_accuracy_in_loss: bool,
) -> Tuple[np.ndarray, Any, pd.DataFrame]:
    """Run brute-force optimization to find sensor distribution parameters."""
    johnson_parameter_search_range, search_range_inputs = sf.get_search_range()
    sensor_results = brute(
        sf.johnsonsu_icgm_sensor,
        johnson_parameter_search_range,
        args=(
            true_bg_trace,
            special_controls_thresholds,
            n_sensors,
            bias_type,
            bias_drift_type,
            delay,
            random_seed,
            verbose,
            use_g6_accuracy_in_loss,
        ),
        workers=-1,
        full_output=True,
        finish=fmin,
    )
    return sensor_results, search_range_inputs


def _extract_dist_params(
    sensor_results: Tuple[np.ndarray, ...],
) -> Tuple[float, float, float, float, float, float, float, float]:
    """Extract distribution parameters from brute results."""
    dist_params = sensor_results[0]
    (
        a,
        b,
        mu,
        sigma,
        noise_coefficient,
        bias_drift_range_min,
        bias_drift_range_max,
        bias_drift_oscillations,
    ) = dist_params
    return (
        a,
        b,
        mu,
        sigma,
        noise_coefficient,
        bias_drift_range_min,
        bias_drift_range_max,
        bias_drift_oscillations,
    )


def _generate_icgm_traces(
    true_bg_trace: np.ndarray,
    dist_params: Tuple[float, float, float, float],
    n_sensors: int,
    bias_type: str,
    bias_drift_type: str,
    bias_drift_range: List[float],
    bias_drift_oscillations: float,
    noise_coefficient: float,
    delay: int,
    random_seed: int,
) -> Tuple[np.ndarray, pd.DataFrame]:
    """Generate iCGM sensor traces using optimized parameters."""
    return sf.generate_icgm_sensors(
        true_bg_trace,
        dist_params=dist_params,
        n_sensors=n_sensors,
        bias_type=bias_type,
        bias_drift_type=bias_drift_type,
        bias_drift_range=bias_drift_range,
        bias_drift_oscillations=bias_drift_oscillations,
        noise_coefficient=noise_coefficient,
        delay=delay,
        random_seed=random_seed,
    )


def _compute_metrics(
    true_bg_trace: np.ndarray,
    icgm_traces: np.ndarray,
    n_sensors: int,
    use_g6_accuracy_in_loss: bool,
) -> Tuple[pd.DataFrame, pd.DataFrame, float, float, pd.DataFrame]:
    """Compute overall metrics, special controls, and loss."""
    df = sf.preprocess_data(
        true_bg_trace, icgm_traces, icgm_range=[40, 400], ysi_range=[0, 900]
    )
    icgm_special_controls_table = sf.calc_icgm_sc_table(df, "generic")
    g6_loss, g6_table = sf.calc_dexcom_loss(df, n_sensors)
    if not use_g6_accuracy_in_loss:
        g6_loss = np.nan
    loss_score, percent_pass = sf.calc_icgm_special_controls_loss(
        icgm_special_controls_table, g6_loss
    )
    overall_metrics_table = sf.calc_overall_metrics(df)
    overall_metrics_table.loc["ICGM_PASS%", "icgmSensorResults"] = percent_pass
    overall_metrics_table.loc["LOSS_SCORE", "icgmSensorResults"] = loss_score
    return df, icgm_special_controls_table, g6_loss, percent_pass, overall_metrics_table


def _compute_individual_sensor_results(
    df: pd.DataFrame,
    trace_len: int,
    n_sensors: int,
    g6_loss: float,
) -> Tuple[List[pd.DataFrame], List[np.ndarray], List[np.ndarray]]:
    """Compute per-sensor metrics and special controls."""
    sensor_metrics: List[pd.DataFrame] = []
    sensor_nPairs: List[np.ndarray] = []
    sensor_icgmSensorResults: List[np.ndarray] = []
    for i in range(n_sensors):
        ind_sensor_df = df.iloc[trace_len * i : trace_len * (i + 1)]
        ind_sensor_special_controls_table = sf.calc_icgm_sc_table(
            ind_sensor_df, "generic"
        )
        loss_score, percent_pass = sf.calc_icgm_special_controls_loss(
            ind_sensor_special_controls_table, g6_loss
        )
        sensor_metrics_table = sf.calc_overall_metrics(ind_sensor_df)
        sensor_metrics_table.loc["ICGM_PASS%", "icgmSensorResults"] = percent_pass
        sensor_metrics_table.loc["LOSS_SCORE", "icgmSensorResults"] = loss_score
        sensor_nPairs.append(
            ind_sensor_special_controls_table["nPairs"].values
        )
        sensor_icgmSensorResults.append(
            ind_sensor_special_controls_table["icgmSensorResults"].values
        )
        sensor_metrics.append(sensor_metrics_table.T)
    return sensor_metrics, sensor_nPairs, sensor_icgmSensorResults


def _build_individual_sensor_properties(
    individual_sensor_properties: pd.DataFrame,
    sensor_metrics: List[pd.DataFrame],
    sensor_nPairs: List[np.ndarray],
    sensor_icgmSensorResults: List[np.ndarray],
    icgm_special_controls_table: pd.DataFrame,
) -> pd.DataFrame:
    """Assemble individual sensor properties DataFrame."""
    sensor_nPair_cols = (
        icgm_special_controls_table.T.add_suffix("_nPairs").columns
    )
    sensor_results_cols = (
        icgm_special_controls_table.T.add_suffix("_results").columns
    )
    sensor_nPairs_df = pd.DataFrame(sensor_nPairs, columns=sensor_nPair_cols)
    sensor_icgmSensorResults_df = pd.DataFrame(
        sensor_icgmSensorResults, columns=sensor_results_cols
    )
    ind_sensor_metrics = pd.concat(sensor_metrics).reset_index(drop=True)
    individual_sensor_properties.reset_index(drop=True, inplace=True)
    return pd.concat(
        [
            individual_sensor_properties,
            ind_sensor_metrics,
            sensor_nPairs_df,
            sensor_icgmSensorResults_df,
        ],
        axis=1,
    )


def _build_dist_df(
    dist_params: Tuple[float, float, float, float, float, float, float, float],
    bias_drift_type: str,
) -> pd.DataFrame:
    """Build DataFrame with distribution parameters."""
    (
        a,
        b,
        mu,
        sigma,
        noise_coefficient,
        bias_drift_range_min,
        bias_drift_range_max,
        bias_drift_oscillations,
    ) = dist_params
    dist_param_names = [
        "a",
        "b",
        "mu",
        "sigma",
        "batch_noise_coefficient",
        "bias_drift_range_min",
        "bias_drift_range_max",
        "batch_bias_drift_oscillations",
    ]
    dist_df = pd.DataFrame(
        dist_params,
        columns=["icgmSensorResults"],
        index=dist_param_names,
    )
    dist_df.loc["bias_drift_type"] = bias_drift_type
    return dist_df


def _build_batch_sensor_properties(
    input_settings_table: pd.DataFrame,
    true_df_inputs: pd.DataFrame,
    search_range_inputs: pd.DataFrame,
    dist_df: pd.DataFrame,
    overall_metrics_table: pd.DataFrame,
    g6_table: pd.DataFrame,
    icgm_special_controls_table: pd.DataFrame,
) -> pd.DataFrame:
    """Assemble batch sensor properties DataFrame."""
    results_df = pd.concat(
        [
            input_settings_table,
            true_df_inputs,
            search_range_inputs,
            dist_df,
            overall_metrics_table,
            g6_table,
        ],
        sort=False,
    )
    batch_sensor_properties = results_df[~results_df.index.duplicated(keep="first")]
    sc_letters = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K"]
    batch_sensor_properties.drop(index=sc_letters, inplace=True)
    batch_sensor_properties.drop(columns=["dexG6"], inplace=True)
    batch_sc_npairs = pd.DataFrame(
        icgm_special_controls_table["nPairs"].T.add_suffix("_nPairs")
    )
    batch_sc_npairs.columns = ["icgmSensorResults"]
    batch_sc_results = pd.DataFrame(
        icgm_special_controls_table["icgmSensorResults"].T.add_suffix("_results")
    )
    return pd.concat(
        [batch_sensor_properties, batch_sc_npairs, batch_sc_results]
    )


def icgm_simulator_old(
    special_controls_criteria_thresholds: Optional[List[float]] = None,
    n_sensors: int = 3,
    use_g6_accuracy_in_loss: bool = False,
    bias_type: str = "percentage_of_value",
    bias_drift_type: str = "random",
    random_seed: int = 0,
    verbose: bool = False,
    true_bg_trace: Optional[np.ndarray] = None,
    true_dataset_name: str = "default",
) -> Tuple[np.ndarray, pd.DataFrame, pd.DataFrame]:
    """
    Simulate iCGM sensors and compute compliance metrics.

    Parameters
    ----------
    special_controls_criteria_thresholds : list of float, optional
        Thresholds for criteria A-G (default: [0.85, 0.70, 0.80, 0.98, 0.99, 0.99, 0.87]).
    n_sensors : int, optional
        Number of sensors to simulate (default: 3).
    use_g6_accuracy_in_loss : bool, optional
        Whether to use G6 accuracy in loss (default: False).
    bias_type : str, optional
        Type of bias (default: "percentage_of_value").
    bias_drift_type : str, optional
        Type of bias drift (default: "random").
    random_seed : int, optional
        Random seed for reproducibility (default: 0).
    verbose : bool, optional
        Verbose output (default: False).
    true_bg_trace : np.ndarray, optional
        True BG trace. If empty, a default sinusoid is created.
    true_dataset_name : str, optional
        Name of the true dataset (default: "default").

    Returns
    -------
    tuple
        (icgm_traces, individual_sensor_properties, batch_sensor_properties)
    """
    if special_controls_criteria_thresholds is None:
        special_controls_criteria_thresholds = [
            0.85, 0.70, 0.80, 0.98, 0.99, 0.99, 0.87,
        ]

    delay = _get_delay(use_g6_accuracy_in_loss)
    np.random.seed(seed=random_seed)

    input_settings_table = sf.capture_settings(
        n_sensors,
        use_g6_accuracy_in_loss,
        bias_type,
        bias_drift_type,
        delay,
        random_seed,
    )

    # Step 1: Starting true trace
    if true_bg_trace is None or len(true_bg_trace) == 0:
        print("NO BG TRACE GIVEN! \n Creating 48 hour sinusoid dataset.")
        true_bg_trace, true_df_inputs, true_dataset_name = _create_default_trace(
            random_seed
        )
    else:
        true_df_inputs = _build_true_df_inputs(true_bg_trace, true_dataset_name)

    # Step 2: Get initial Johnson SU distribution parameters
    sensor_results, search_range_inputs = _run_brute_optimization(
        true_bg_trace,
        special_controls_criteria_thresholds,
        n_sensors,
        bias_type,
        bias_drift_type,
        delay,
        random_seed,
        verbose,
        use_g6_accuracy_in_loss,
    )

    dist_params = _extract_dist_params(sensor_results)
    (
        a,
        b,
        mu,
        sigma,
        noise_coefficient,
        bias_drift_range_min,
        bias_drift_range_max,
        bias_drift_oscillations,
    ) = dist_params
    bias_drift_range = [bias_drift_range_min, bias_drift_range_max]

    # Step 3: Apply the results
    icgm_traces, individual_sensor_properties = _generate_icgm_traces(
        true_bg_trace,
        dist_params=(a, b, mu, sigma),
        n_sensors=n_sensors,
        bias_type=bias_type,
        bias_drift_type=bias_drift_type,
        bias_drift_range=bias_drift_range,
        bias_drift_oscillations=bias_drift_oscillations,
        noise_coefficient=noise_coefficient,
        delay=delay,
        random_seed=random_seed,
    )

    # Compute metrics
    df, icgm_special_controls_table, g6_loss, percent_pass, overall_metrics_table = (
        _compute_metrics(
            true_bg_trace, icgm_traces, n_sensors, use_g6_accuracy_in_loss
        )
    )

    # Individual sensor results
    trace_len = len(true_bg_trace)
    sensor_metrics, sensor_nPairs, sensor_icgmSensorResults = (
        _compute_individual_sensor_results(df, trace_len, n_sensors, g6_loss)
    )

    individual_sensor_properties = _build_individual_sensor_properties(
        individual_sensor_properties,
        sensor_metrics,
        sensor_nPairs,
        sensor_icgmSensorResults,
        icgm_special_controls_table,
    )

    # Build distribution DataFrame
    dist_df = _build_dist_df(dist_params, bias_drift_type)

    # Build batch sensor properties
    batch_sensor_properties = _build_batch_sensor_properties(
        input_settings_table,
        true_df_inputs,
        search_range_inputs,
        dist_df,
        overall_metrics_table,
        g6_table,
        icgm_special_controls_table,
    )

    return icgm_traces, individual_sensor_properties, batch_sensor_properties