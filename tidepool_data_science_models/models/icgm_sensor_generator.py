"""
Creates iCGM Sensors given a trueBG trace

The Dexcom G6 Specifications in this file are publicly available from:
    “EVALUATION OF AUTOMATIC CLASS III DESIGNATION FOR
    Dexcom G6 Continuous Glucose Monitoring System.” n.d.
    https://www.accessdata.fda.gov/cdrh_docs/reviews/DEN170088.pdf.

"""

# %% Libraries
import copy
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from scipy.optimize import brute, fmin
from tidepool_data_science_models.models.icgm_sensor import iCGMSensor
import tidepool_data_science_models.models.icgm_sensor_generator_functions as sf
import multiprocessing

multiprocessing.set_start_method("fork")


# %% Definitions
class iCGMSensorGenerator(object):
    """iCGM Sensor Generator object which fits a Johnsonsu distribution to a true_bg_trace
    and generates sensors using this distribution"""

    def __init__(
        self,
        sc_thresholds: Optional[List[float]] = None,
        batch_training_size: int = 30,
        use_g6_accuracy_in_loss: bool = False,
        bias_type: str = "percentage_of_value",
        bias_drift_type: str = "random",
        max_number_of_spurious_events_per_10_days: int = 0,
        random_seed: int = 0,
        verbose: bool = False,
        true_bg_trace: Optional[np.ndarray] = None,
        true_dataset_name: str = "default",
    ) -> None:
        """
        Sensor Generator Initialization

        Parameters
        ----------
        sc_thresholds : float array, optional
            The 7 special control thresholds A-G
        batch_training_size : int
            Number of sensors used when fitting the optimal distribution
        use_g6_accuracy_in_loss : bool
            Whether or not to use the G6 accuracy loss during fit
        bias_type : str
            Type of overall bias used which defines the normalization factor
        bias_drift_type : str
            Type of drift used in the sensor bias (random, linear, none)
        max_number_of_spurious_events_per_10_days : int
            Defaults to no (0) spurious events
        random_seed : int
            Random seed used throughout generator for reproducible sensors and values
        verbose : bool
            Verbosity setting for the brute force distribution parameter search
        true_bg_trace : float array, optional
            The time-series of true bgs the iCGM distribution is fit to
        true_dataset_name : str
            Name of the true bg dataset used to fit
        """
        self.set_sc_thresholds(sc_thresholds)
        self.set_batch_training_size(batch_training_size)
        self.set_use_g6_accuracy_in_loss(use_g6_accuracy_in_loss)
        self.set_bias_type(bias_type)
        self.set_bias_drift_type(bias_drift_type)
        self.set_max_number_of_spurious_events_per_10_days(
            max_number_of_spurious_events_per_10_days
        )
        self.set_random_seed(random_seed)
        self.set_verbose(verbose)
        self.set_true_bg_trace(true_bg_trace)
        self.set_true_dataset_name(true_dataset_name)

        self.johnson_parameter_search_range: Any
        self.search_range_inputs: Any
        self.johnson_parameter_search_range, self.search_range_inputs = (
            sf.get_search_range(
                NUMBER_OF_SPURIOUS_VALUES_IN_10_DAYS_MAX=(
                    self.max_number_of_spurious_events_per_10_days
                ),
            )
        )

        # set the random seed for reproducibility
        np.random.seed(seed=self.random_seed)

        self.icgm_traces: Optional[np.ndarray] = None
        self.individual_sensor_properties: Optional[pd.DataFrame] = None
        self.batch_sensor_brute_search_results: Optional[
            Tuple[np.ndarray, float, np.ndarray, np.ndarray]
        ] = None
        self.batch_sensor_properties: Optional[pd.DataFrame] = None
        self.dist_params: Optional[np.ndarray] = None
        self.icgm_traces_used_in_training: Optional[np.ndarray] = None
        self.icgm_special_controls_accuracy_table: Optional[pd.DataFrame] = None
        self.g6_loss: Optional[Union[float, np.ndarray]] = None
        self.g6_table: Optional[pd.DataFrame] = None
        self.loss_of_best_search: Optional[float] = None
        self.percent_pass: Optional[float] = None
        self.n_sensors: Optional[int] = None
        self.sensors: Optional[List[iCGMSensor]] = None

        return

    # ----------------------------------------------------------------------
    # Setter methods
    # ----------------------------------------------------------------------
    def set_sc_thresholds(self, sc_thresholds: Optional[List[float]]) -> None:
        """Set the special control thresholds A-G."""
        if sc_thresholds is None:
            sc_thresholds = [
                0.85,
                0.70,
                0.80,
                0.98,
                0.99,
                0.99,
                0.87,
            ]
        self.sc_thresholds = sc_thresholds

    def set_batch_training_size(self, batch_training_size: int) -> None:
        """Set the batch training size."""
        self.batch_training_size = batch_training_size

    def set_use_g6_accuracy_in_loss(self, use_g6_accuracy_in_loss: bool) -> None:
        """Set whether to use G6 accuracy in loss and update delay accordingly."""
        self.use_g6_accuracy_in_loss = use_g6_accuracy_in_loss
        # pick delay based upon data in:
        # Vettoretti et al., 2019, Sensors 2019, 19, 5320
        if use_g6_accuracy_in_loss:
            self.delay = 5  # time delay between iCGM value and true value
        else:
            self.delay = 10

    def set_bias_type(self, bias_type: str) -> None:
        """Set the bias type."""
        self.bias_type = bias_type

    def set_bias_drift_type(self, bias_drift_type: str) -> None:
        """Set the bias drift type."""
        self.bias_drift_type = bias_drift_type

    def set_max_number_of_spurious_events_per_10_days(
        self, max_number_of_spurious_events_per_10_days: int
    ) -> None:
        """Set the maximum number of spurious events per 10 days."""
        self.max_number_of_spurious_events_per_10_days = (
            max_number_of_spurious_events_per_10_days
        )

    def set_random_seed(self, random_seed: int) -> None:
        """Set the random seed."""
        self.random_seed = random_seed

    def set_verbose(self, verbose: bool) -> None:
        """Set the verbosity flag."""
        self.verbose = verbose

    def set_true_bg_trace(self, true_bg_trace: Optional[np.ndarray]) -> None:
        """Set the true BG trace."""
        self.true_bg_trace = true_bg_trace

    def set_true_dataset_name(self, true_dataset_name: str) -> None:
        """Set the true dataset name."""
        self.true_dataset_name = true_dataset_name

    # ----------------------------------------------------------------------
    # Core methods
    # ----------------------------------------------------------------------
    def fit(self, true_bg_trace: Optional[np.ndarray] = None) -> None:
        """Fits the optimal sensor characteristics fit to a true_bg_trace
        using a brute search range

        Parameters
        ----------
        true_bg_trace : float array, optional
            The true_bg_trace (mg/dL) used to fit a johnsonsu distribution
        """
        if true_bg_trace is None:
            raise Exception("No true_bg_trace given")

        self.true_bg_trace = true_bg_trace

        batch_sensor_brute_search_results = brute(
            sf.johnsonsu_icgm_sensor,
            self.johnson_parameter_search_range,
            args=(
                true_bg_trace,
                self.sc_thresholds,
                self.batch_training_size,
                self.bias_type,
                self.bias_drift_type,
                self.delay,
                self.random_seed,
                self.verbose,
                self.use_g6_accuracy_in_loss,
            ),
            workers=-1,
            full_output=True,
            finish=fmin,
        )

        self.batch_sensor_brute_search_results = batch_sensor_brute_search_results
        self.dist_params = self.batch_sensor_brute_search_results[0]

        # %% add in check that optimal result passed
        self.generate_sensors(self.batch_training_size, sensor_start_datetime=0)
        self.icgm_traces_used_in_training = copy.deepcopy(self.icgm_traces)
        self.icgm_traces = None

        temp_df: pd.DataFrame = sf.preprocess_data(
            true_bg_trace,
            self.icgm_traces_used_in_training,
            icgm_range=[40, 400],
            ysi_range=[0, 900],
        )

        self.icgm_special_controls_accuracy_table = sf.calc_icgm_sc_table(
            temp_df, "generic"
        )

        if self.use_g6_accuracy_in_loss:
            self.g6_loss, self.g6_table = sf.calc_dexcom_loss(
                temp_df, self.batch_training_size
            )
        else:
            self.g6_loss, self.g6_table = np.nan, np.nan

        self.loss_of_best_search, self.percent_pass = (
            sf.calc_icgm_special_controls_loss(
                self.icgm_special_controls_accuracy_table, self.g6_loss
            )
        )

        return

    def generate_sensors(
        self,
        n_sensors: int,
        sensor_start_datetime: Union[int, float],
        sensor_start_time_index: int = 0,
    ) -> List[iCGMSensor]:
        """Generate a list of iCGM sensor objects.

        Parameters
        ----------
        n_sensors : int
            Number of sensors to generate.
        sensor_start_datetime : int or float
            Start datetime for the sensors.
        sensor_start_time_index : int, optional
            Start time index.

        Returns
        -------
        list of iCGMSensor
            Generated sensor objects.
        """
        if self.dist_params is None:
            raise Exception(
                "iCGM Sensor Generator has not been fit() "
                "to a true_bg_trace distribution."
            )

        (
            a,
            b,
            mu,
            sigma,
            noise_coefficient,
            bias_drift_range_min,
            bias_drift_range_max,
            bias_drift_oscillations,
            number_of_spurious_events_per_10_days,
        ) = self.dist_params

        bias_drift_range = [bias_drift_range_min, bias_drift_range_max]

        # STEP 3 apply the results
        # Convert to a generate_sensor(global_params) --> Sensor(obj)
        self.icgm_traces, self.individual_sensor_properties = (
            sf.generate_icgm_sensors(
                self.true_bg_trace,
                dist_params=self.dist_params[:4],
                n_sensors=n_sensors,
                bias_type=self.bias_type,
                bias_drift_type=self.bias_drift_type,
                bias_drift_range=bias_drift_range,
                bias_drift_oscillations=bias_drift_oscillations,
                noise_coefficient=noise_coefficient,
                number_of_spurious_events_per_10_days=(
                    number_of_spurious_events_per_10_days
                ),
                delay=self.delay,
                random_seed=self.random_seed,
            )
        )

        sensors: List[iCGMSensor] = []

        for sensor_num in range(n_sensors):
            sensor_properties: pd.Series = (
                self.individual_sensor_properties.loc[sensor_num]
            )
            sensors.append(
                iCGMSensor(
                    sensor_properties=sensor_properties,
                    time_index=sensor_start_time_index,
                    current_datetime=sensor_start_datetime,
                )
            )

        self.n_sensors = n_sensors
        self.sensors = sensors  # Array of sensor objects

        return sensors