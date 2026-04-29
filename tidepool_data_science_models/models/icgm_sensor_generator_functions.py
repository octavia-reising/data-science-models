import numpy as np
import datetime
from typing import Union


# Constants
STEADY_STATE_IOB_FACTOR_FDA: float = 2.111517
MINUTES_PER_HOUR: int = 60
INSULIN_DECAY_8HR_EPSILON: float = 1e-2


class TreatmentModel:
    """Represents a treatment model with specific parameters."""

    def __init__(self, steady_state_iob_factor: float = STEADY_STATE_IOB_FACTOR_FDA,
                 insulin_decay_epsilon: float = INSULIN_DECAY_8HR_EPSILON) -> None:
        self.steady_state_iob_factor: float = steady_state_iob_factor
        self.insulin_decay_epsilon: float = insulin_decay_epsilon


class ModelConfig:
    """Configuration for model settings using setter methods."""

    def __init__(self) -> None:
        self._insulin_model: TreatmentModel = TreatmentModel()

    def set_insulin_model(self, model: TreatmentModel) -> None:
        """Set the insulin treatment model."""
        self._insulin_model = model

    def get_insulin_model(self) -> TreatmentModel:
        """Get the current insulin treatment model."""
        return self._insulin_model


def get_timeseries(num_hours: float, five_min: bool = False) -> np.ndarray:
    """
    Get a numpy array filled with values at every 1 minute or 5 minutes for the duration.

    Parameters
    ----------
    num_hours : float
        Number of hours for the time series.
    five_min : bool, optional
        Whether to get 5 minute increments (default is False).

    Returns
    -------
    np.ndarray
        The time series in minutes.
    """
    minutes_in_model: int = int(num_hours * MINUTES_PER_HOUR)

    if five_min:
        t: np.ndarray = np.arange(0, minutes_in_model, 5)
    else:
        t = np.arange(0, minutes_in_model, 1)

    return t


def get_figure_filename(short_name: str, version: str,
                        dataset_name: str = "simulated",
                        extension: str = "png") -> str:
    """
    Get filename according to Data Science governance agreed format.

    Format: <short-name>_<date>_<dataset-name>_<version>.<extension>

    Parameters
    ----------
    short_name : str
        Short description of the figure.
    version : str
        Which version of code generated it.
    dataset_name : str, optional
        The data used in the figure (default is "simulated").
    extension : str, optional
        The file extension (default is "png").

    Returns
    -------
    str
        The figure filename.
    """
    date_str: str = datetime.datetime.now().strftime("%Y-%m-%d_%H:%M-%p")
    return "{short_name}_{date}_{version}_{dataset_name}.{extension}".format(
        short_name=short_name,
        date=date_str,
        version=version,
        dataset_name=dataset_name,
        extension=extension
    )