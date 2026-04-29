import numpy as np
import sys
import datetime
import copy
from typing import Any, Dict, List, Optional, Tuple, Union
import pandas as pd


class SensorExpiredError(Exception):
    pass


class Sensor(object):
    """Base CGM Sensor Class"""

    def __init__(self) -> None:
        return

    def get_bg(self, true_bg: float) -> float:
        raise NotImplementedError

    def get_bg_trace(self, true_bg_trace: np.ndarray) -> List[float]:
        raise NotImplementedError

    def get_state(self) -> None:
        pass

    def update(self, time: Any) -> None:
        pass


class SensorState(object):
    def __init__(self, **kwargs: Any) -> None:
        self.sensor_bg: Optional[float] = kwargs.get("sensor_bg")
        self.sensor_bg_prediction: Optional[Union[float, List[float]]] = (
            kwargs.get("sensor_bg_prediction")
        )


class iCGMSensor(Sensor):
    """iCGM Sensor Object

    Parameters
    ----------
    sensor_properties : pandas DataFrame object
        A set of sensor properties needed to initialize an iCGM Sensor
    sensor_life_days : int
        The number of days the sensor will last.
    time_index : int
        The internal time of the sensor, used for errors and drift over
        the sensor life. (1 = 5 minutes, 2 = 10 minutes, etc)
    current_datetime : datetime.datetime or None
        The datetime timestamp associated with the time_index
    """

    def __init__(
        self,
        current_datetime: Optional[datetime.datetime],
        sensor_properties: pd.DataFrame,
        sensor_life_days: int = 10,
        time_index: int = 0,
    ) -> None:
        super().__init__()

        if sensor_properties is None:
            raise Exception("No Sensor Properties Given")

        if sensor_life_days <= 0 or not isinstance(sensor_life_days, int):
            raise Exception(
                "iCGM Sensor's sensor_life_days must be a "
                "positive non-zero integer"
            )

        self.minutes_per_reading: int = 5
        self.num_readings_24hrs: int = int(24 * 60 / self.minutes_per_reading)

        self.current_sensor_bg: Optional[float] = None
        self.current_sensor_bg_prediction: Optional[
            Union[float, List[float]]
        ] = None

        self.sensor_life_days: int = sensor_life_days
        self.time_index: int = time_index
        self.current_datetime: Optional[
            datetime.datetime
        ] = current_datetime

        self.validate_time_index(self.time_index)

        self.reading_delay_buffer: List[float] = []
        self.sensor_bg_history: List[float] = []
        self.datetime_history: List[datetime.datetime] = []

        self.initial_bias: float = (
            sensor_properties["initial_bias"].values[0]
        )
        self.phi_drift: float = (
            sensor_properties["phi_drift"].values[0]
        )
        self.bias_drift_range_start: float = (
            sensor_properties["bias_drift_range_start"].values[0]
        )
        self.bias_drift_range_end: float = (
            sensor_properties["bias_drift_range_end"].values[0]
        )
        self.bias_drift_oscillations: float = (
            sensor_properties["bias_drift_oscillations"].values[0]
        )
        self.bias_norm_factor: float = (
            sensor_properties["bias_norm_factor"].values[0]
        )
        self.noise_coefficient: float = (
            sensor_properties["noise_coefficient"].values[0]
        )
        self.delay_minutes: float = (
            sensor_properties["delay"].values[0]
        )
        self.random_seed: int = (
            sensor_properties["random_seed"].values[0]
        )
        self.bias_drift_type: str = (
            sensor_properties["bias_drift_type"].values[0]
        )

        self.calculate_sensor_bias_properties()

    def get_state(self) -> SensorState:
        return SensorState(
            sensor_bg=self.current_sensor_bg,
            sensor_bg_prediction=self.current_sensor_bg_prediction,
        )

    def validate_time_index(self, time_index: int) -> None:
        """Checks if the proposed sensor time index is within sensor life."""
        before_sensor_starts = time_index < 0
        after_sensor_expires = time_index > (
            self.sensor_life_days * self.num_readings_24hrs - 1
        )
        if before_sensor_starts or after_sensor_expires:
            raise Exception(
                f"Sensor time_index {time_index} outside of sensor life!"
            )

    def store(self) -> None:
        """Store the current sensor state into history."""
        self.sensor_bg_history.append(self.current_sensor_bg)
        self.datetime_history.append(self.current_datetime)

    def update(
        self, next_datetime: datetime.datetime, **kwargs: Any
    ) -> None:
        """Step the sensor clock time forward."""
        if self.is_sensor_expired():
            raise SensorExpiredError("Sensor has expired.")

        true_bg: Optional[float] = kwargs.get("patient_true_bg")
        true_bg_prediction: Optional[
            Union[float, List[float]]
        ] = kwargs.get("patient_true_bg_prediction")

        self.current_sensor_bg = self.get_bg(true_bg)

        self.current_sensor_bg_prediction = None
        if true_bg_prediction is not None:
            self.current_sensor_bg_prediction = self.get_bg_trace(
                true_bg_prediction
            )

        self.store()
        self.time_index += 1
        self.current_datetime = next_datetime

    def is_sensor_expired(self) -> bool:
        """
        Determine if sensor has expired.

        Returns
        -------
        bool
        """
        return self.time_index >= (
            self.sensor_life_days * self.num_readings_24hrs
        )

    def calculate_sensor_bias_properties(self) -> None:
        """Calculate time series noise and bias drift properties."""
        num_days = 10

        np.random.seed(seed=self.random_seed)

        self.noise = np.random.normal(
            loc=0,
            scale=np.max([self.noise_coefficient, sys.float_info.epsilon]),
            size=self.num_readings_24hrs * num_days,
        )

        self.bias_factor = (self.bias_norm_factor + self.initial_bias) / (
            np.max([self.bias_norm_factor, 1])
        )

        if self.bias_drift_type == "random":
            t = np.linspace(
                0,
                (self.bias_drift_oscillations * np.pi),
                self.num_readings_24hrs * num_days,
            )
            sn = np.sin(t + self.phi_drift)
            self.drift_multiplier = np.interp(
                sn,
                (-1, 1),
                (self.bias_drift_range_start, self.bias_drift_range_start),
            )

        elif self.bias_drift_type == "linear":
            print("No 'linear' bias_drift_type implemented in iCGM Sensor")
            raise NotImplementedError

        elif self.bias_drift_type == "none":
            self.drift_multiplier = np.ones(
                self.num_readings_24hrs * num_days
            )

    def get_bg(self, true_bg_value: Optional[float]) -> float:
        """
        Calculate the iCGM value.

        If the sensor has a delay, the true_bg_value is stored and the
        delayed value from true_bg_history is used.

        Parameters
        ----------
        true_bg_value : float
            The true blood glucose value (mg/dL)

        Returns
        -------
        icgm_value : float
            The generated iCGM value
        """
        if true_bg_value is None:
            raise Exception("True bg must be a valid value, not None")

        delayed_true_bg = np.nan
        self.reading_delay_buffer.append(true_bg_value)
        delay_steps = int(
            self.delay_minutes / self.minutes_per_reading
        )
        if len(self.reading_delay_buffer) > delay_steps:
            delayed_true_bg = self.reading_delay_buffer.pop(0)

        drift_multiplier = self.drift_multiplier[self.time_index]
        noise = self.noise[self.time_index]
        icgm_value = (
            delayed_true_bg * self.bias_factor * drift_multiplier
        ) + noise

        return icgm_value

    def get_bg_trace(self, true_bg_trace: np.ndarray) -> List[float]:
        """
        This is STATELESS. Will compute the trace but not advance the
        state of the sensor. To advance sensor state use the update()
        function.

        Given a trace of true bg values, calculate the sensor bgs using
        the current sensor state.

        Parameters
        ----------
        true_bg_trace : numpy float array
            The true blood glucose value trace (mg/dL)

        Returns
        -------
        sensor_bg_trace : list of float
            The array of iCGM sensor bgs generated from the true_bg_trace
        """
        delay_buffer_original = copy.copy(self.reading_delay_buffer)
        time_index_original = copy.copy(self.time_index)

        sensor_bg_trace: List[float] = []

        for true_bg_value in true_bg_trace:
            sensor_bg = self.get_bg(true_bg_value)
            sensor_bg_trace.append(sensor_bg)
            self.time_index += 1

        self.reading_delay_buffer = delay_buffer_original
        self.time_index = time_index_original

        return sensor_bg_trace

    def prefill_sensor_history(
        self, true_bg_history: List[float]
    ) -> None:
        """Prefill the sensor with true bgs and calculate sensor bgs."""
        history_start_time = self.current_datetime - datetime.timedelta(
            minutes=len(true_bg_history) * 5
        )
        self.current_datetime = history_start_time

        try:
            for true_bg_value in true_bg_history:
                next_datetime = self.current_datetime + datetime.timedelta(
                    minutes=5
                )
                self.update(next_datetime, patient_true_bg=true_bg_value)
        except SensorExpiredError as e:
            e_message = (
                "Trying to prefill past sensor life. "
                + "Establish the sensor at a different time_index "
                + "or prefill with less data."
            )
            raise SensorExpiredError(e_message)

    def get_loop_inputs(
        self,
    ) -> Tuple[List[datetime.datetime], List[int]]:
        """Get two arrays for dates and values, used for Loop input."""
        loop_bg_values = [
            max(40, min(400, round(bg))) if not np.isnan(bg) else 400
            for bg in self.sensor_bg_history
        ]
        return self.datetime_history, loop_bg_values