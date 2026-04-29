#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Refactored iCGM Simulator with setter methods for configuration.
"""

import pandas as pd
import numpy as np
from scipy.optimize import brute, fmin
from typing import List, Optional, Tuple, Union

import tidepool_data_science_models.models.icgm_sensor_functions_OLD as sf


class ICGMSimulator:
    """Simulator for iCGM sensors with configurable parameters via setter methods."""

    def __init__(self) -> None:
        # Default configuration
        self._special_controls_criteria_thresholds: List[float] = [
            0.85, 0.70, 0.80, 0.98, 0.99, 0.99, 0.87,
        ]
        self._n_sensors: int = 3
        self._use_g6_accuracy_in_loss: bool = False
        self._bias_type: str = "percentage_of_value"
        self._bias_drift_type: str = "random"
        self._random_seed: int = 0
        self._verbose: bool = False
        self._true_bg_trace: np.ndarray = np.array([])
        self._true_dataset_name: str = "default"

    # --- Setter methods ---
    def set_special_controls_criteria_thresholds(
        self, thresholds: List[float]
    ) -> None:
        """Set the special controls criteria thresholds (A-G)."""
        self._special_controls_criteria_thresholds = thresholds

    def set_n_sensors(self, n_sensors: int) -> None:
        """Set the number of sensors to simulate."""
        self._n_sensors = n_sensors

    def set_use_g6_accuracy_in_loss(self, use_g6: bool) -> None:
        """Set whether to use G6 accuracy in loss calculation."""
        self._use_g6_accuracy_in_loss = use_g6

    def set_bias_type(self, bias_type: str) -> None:
        """Set the bias type (e.g., 'percentage_of_value')."""
        self._bias_type = bias_type

    def set_bias_drift_type(self, drift_type: str) -> None:
        """Set the bias drift type (e.g., 'random')."""
        self._bias_drift_type = drift_type

    def set_random_seed(self, seed: int) -> None:
        """Set the random seed for reproducibility."""
        self._random_seed = seed

    def set_verbose(self, verbose: bool) -> None:
        """Set verbosity flag."""
        self._verbose = verbose

    def set_true_bg_trace(self, trace: np.ndarray) -> None:
        """Set the true blood glucose trace."""
        self._true_bg_trace = trace

    def set_true_dataset_name(self, name: str) -> None:
        """Set the name of the true dataset."""
        self._true_dataset_name = name

    # --- Internal helper methods ---
    def _compute_delay(self) -> int:
        """Compute delay based on G6 accuracy flag."""
        if self._use_g6_accuracy_in_loss:
            return 5
        return 10

    def _ensure_true_trace(self) -> np.ndarray:
        """If no true trace provided, create a default sinusoid."""
        if len(self._true_bg_trace) == 0:
            print("NO BG TRACE GIVEN! \n Creating 48 hour sinusoid dataset.")
            self._true_dataset_name = "48hours-sinusoid"
            true_df, _ = sf.create_dataset(
                kind="sine",
                N=288 * 2,
                min_value=40,
                max_value=400,
                time_interval=5,
                flat_value=np.nan,
                oscillations=2,
                random_seed=self._random_seed,
            )
            self._true_bg_trace = np.array(true_df["value"])
        return self._true_bg_trace

    def _build_true_df_inputs(self) -> pd.DataFrame:
        """Build DataFrame with true trace metadata."""
        input_names = [
            "TRUE.kind",
            "TRUE.N",
            "TRUE.min_value",
            "TRUE.max_value",
            "TRUE.time_interval",
        ]
        data = [
            self._true_dataset_name,
            len(self._true_bg_trace),
            np.min(self._true_bg_trace),
            np.max(self._true_bg_trace),
            5,
        ]
        return pd.DataFrame(
            data, columns=["icgmSensorResults"], index=input_names
        )

    def _run_optimization(self, delay: int) -> Tuple:
        """Run brute-force optimization to find sensor parameters."""
        johnson_parameter_search_range, search_range_inputs = sf.get_search_range()
        sensor_results = brute(
            sf.johnsonsu_icgm_sensor,
            johnson_parameter_search_range,
            args=(
                self._true_bg_trace,
                self._special_controls_criteria_thresholds,
                self._n_sensors,
                self._bias_type,
                self._bias_drift_type,
                delay,
                self._random_seed,
                self._verbose,
                self._use_g6_accuracy_in_loss,
            ),
            workers=-1,
            full_output=True,
            finish=fmin,
        )
        return sensor_results, search_range_inputs

    def _generate_sensors(
        self, dist_params: np.ndarray, delay: int
    ) -> Tuple[np.ndarray, pd.DataFrame]:
        """Generate iCGM sensor traces and individual properties."""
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

        icgm_traces, individual_sensor_properties = sf.generate_icgm_sensors(
            self._true_bg_trace,
            dist_params=dist_params[:4],
            n_sensors=self._n_sensors,
            bias_type=self._bias_type,
            bias_drift_type=self._bias_drift_type,
            bias_drift_range=bias_drift_range,
            bias_drift_oscillations=bias_drift_oscillations,
            noise_coefficient=noise_coefficient,
            delay=delay,
            random_seed=self._random_seed,
        )
        return icgm_traces, individual_sensor_properties

    def _compute_metrics(
        self, icgm_traces: np.ndarray
    ) -> Tuple[pd.DataFrame, pd.DataFrame, float, float]:
        """Compute overall and per-sensor metrics."""
        df = sf.preprocess_data(
            self._true_bg_trace, icgm_traces, icgm_range=[40, 400], ysi_range=[0, 900]
        )
        icgm_special_controls_table = sf.calc_icgm_sc_table(df, "generic")
        g6_loss, g6_table = sf.calc_dexcom_loss(df, self._n_sensors)
        if not self._use_g6_accuracy_in_loss:
            g6_loss = np.nan
        loss_score, percent_pass = sf.calc_icgm_special_controls_loss(
            icgm_special_controls_table, g6_loss
        )
        overall_metrics_table = sf.calc_overall_metrics(df)
        overall_metrics_table.loc["ICGM_PASS%", "icgmSensorResults"] = percent_pass
        overall_metrics_table.loc["LOSS_SCORE", "icgmSensorResults"] = loss_score
        return df, icgm_special_controls_table, g6_table, overall_metrics_table

    def _compute_individual_sensor_metrics(
        self, df: pd.DataFrame, g6_loss: float
    ) -> pd.DataFrame:
        """Compute metrics for each individual sensor."""
        trace_len = len(self._true_bg_trace)
        sensor_nPairs = []
        sensor_icgmSensorResults = []
        sensor_metrics = []
        for i in range(self._n_sensors):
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

        sensor_nPair_cols = (
            sf.calc_icgm_sc_table(df, "generic").T.add_suffix("_nPairs").columns
        )
        sensor_results_cols = (
            sf.calc_icgm_sc_table(df, "generic").T.add_suffix("_results").columns
        )
        sensor_nPairs_df = pd.DataFrame(sensor_nPairs, columns=sensor_nPair_cols)
        sensor_icgmSensorResults_df = pd.DataFrame(
            sensor_icgmSensorResults, columns=sensor_results_cols
        )
        ind_sensor_metrics = pd.concat(sensor_metrics).reset_index(drop=True)
        return pd.concat(
            [
                ind_sensor_metrics,
                sensor_nPairs_df,
                sensor_icgmSensorResults_df,
            ],
            axis=1,
        )

    def _build_batch_properties(
        self,
        input_settings_table: pd.DataFrame,
        true_df_inputs: pd.DataFrame,
        search_range_inputs: pd.DataFrame,
        dist_params: np.ndarray,
        overall_metrics_table: pd.DataFrame,
        g6_table: pd.DataFrame,
        icgm_special_controls_table: pd.DataFrame,
    ) -> pd.DataFrame:
        """Assemble the batch sensor properties DataFrame."""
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
            dist_params, columns=["icgmSensorResults"], index=dist_param_names
        )
        dist_df.loc["bias_drift_type"] = self._bias_drift_type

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

        batch_sc_table = icgm_special_controls_table
        batch_sc_npairs = pd.DataFrame(
            batch_sc_table["nPairs"].T.add_suffix("_nPairs")
        )
        batch_sc_npairs.columns = ["icgmSensorResults"]
        batch_sc_results = pd.DataFrame(
            batch_sc_table["icgmSensorResults"].T.add_suffix("_results")
        )
        batch_sensor_properties = pd.concat(
            [batch_sensor_properties, batch_sc_npairs, batch_sc_results]
        )
        return batch_sensor_properties

    # --- Main simulation method ---
    def simulate(
        self,
    ) -> Tuple[np.ndarray, pd.DataFrame, pd.DataFrame]:
        """Run the iCGM simulation with current configuration.

        Returns:
            Tuple of (icgm_traces, individual_sensor_properties, batch_sensor_properties)
        """
        # Set random seed
        np.random.seed(seed=self._random_seed)

        # Capture settings
        delay = self._compute_delay()
        input_settings_table = sf.capture_settings(
            self._n_sensors,
            self._use_g6_accuracy_in_loss,
            self._bias_type,
            self._bias_drift_type,
            delay,
            self._random_seed,
        )

        # Ensure true trace exists
        self._ensure_true_trace()
        true_df_inputs = self._build_true_df_inputs()

        # Run optimization
        sensor_results, search_range_inputs = self._run_optimization(delay)
        dist_params = sensor_results[0]

        # Generate sensors
        icgm_traces, individual_sensor_properties = self._generate_sensors(
            dist_params, delay
        )

        # Compute metrics
        df, icgm_special_controls_table, g6_table, overall_metrics_table = (
            self._compute_metrics(icgm_traces)
        )

        # Compute individual sensor metrics
        g6_loss, _ = sf.calc_dexcom_loss(df, self._n_sensors)
        if not self._use_g6_accuracy_in_loss:
            g6_loss = np.nan
        individual_sensor_metrics = self._compute_individual_sensor_metrics(
            df, g6_loss
        )
        individual_sensor_properties.reset_index(drop=True, inplace=True)
        individual_sensor_properties = pd.concat(
            [individual_sensor_properties, individual_sensor_metrics], axis=1
        )

        # Build batch properties
        batch_sensor_properties = self._build_batch_properties(
            input_settings_table,
            true_df_inputs,
            search_range_inputs,
            dist_params,
            overall_metrics_table,
            g6_table,
            icgm_special_controls_table,
        )

        return icgm_traces, individual_sensor_properties, batch_sensor_properties