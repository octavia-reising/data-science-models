import numpy as np
import datetime
from typing import Union, Optional
from enum import Enum


# Some constants
STEADY_STATE_IOB_FACTOR_FDA: float = 2.111517
MINUTES_PER_HOUR: int = 60

# Small value for non-exact comparisons
EPSILON_TEST: float = 1e-5

# a value close to zero to check unit insulin decays
INSULIN_DECAY_8HR_EPSILON: float = 1e-2


class TreatmentModel(Enum):
    """Enumeration of supported treatment models."""
    INSULIN = "insulin"
    GLUCOSE = "glucose"
    # Add other models as needed


class ModelConfig:
    """Configuration for a treatment model with setter methods."""

    def __init__(self) -> None:
        self._model: Optional[TreatmentModel] = None

    def set_insulin_model(self, model: TreatmentModel) -> None:
        """Set the insulin model.

        Args:
            model: The treatment model to use.
        """
        if not isinstance(model, TreatmentModel):
            raise TypeError("model must be a TreatmentModel enum value")
        self._model = model

    def set_glucose_model(self, model: TreatmentModel) -> None:
        """Set the glucose model.

        Args:
            model: The treatment model to use.
        """
        if not isinstance(model, TreatmentModel):
            raise TypeError("model must be a TreatmentModel enum value")
        self._model = model

    def get_model(self) -> Optional[TreatmentModel]:
        """Return the currently set model."""
        return self._model


def get_timeseries(num_hours: float, five_min: bool = False) -> np.ndarray:
    """
    Get a numpy array filled with values at every 1 minute or 5 minutes for the duration
    num_hours.

    Parameters
    ----------
    num_hours: float
        Number of hours for the time series

    five_min: bool
        Whether to get 5 minute increments

    Returns
    -------
    np.ndarray
        The time series
    """
    minutes_in_model: int = int(num_hours * 60)  # hr * 60 minutes/hr

    if five_min:
        t: np.ndarray = np.arange(0, minutes_in_model, 5)  # every 5 minutes
    else:
        t = np.arange(0, minutes_in_model, 1)  # in minutes

    return t


def get_figure_filename(
    short_name: str,
    version: str,
    dataset_name: str = "simulated",
    extension: str = "png"
) -> str:
    """
    Get filename according to Data Science governance agreed format:

    <short-name>_<date>_<dataset-name>_<version>.<extension>

    Parameters
    ----------
    short_name: str
        Short description of the figure

    version: str
        Which version of code generated it

    dataset_name: str
        The data used in the figure

    extension: str
        The file extension

    Returns
    -------
    str:
        The figure name
    """
    return "{short_name}_{date}_{version}_{dataset_name}.{extension}".format(
        **{
            "short_name": short_name,
            "date": datetime.datetime.now().strftime("%Y-%m-%d_%H:%M-%p"),
            "version": version,
            "dataset_name": dataset_name,
            "extension": extension,
        }
    )