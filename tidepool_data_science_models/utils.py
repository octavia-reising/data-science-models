import numpy as np
import datetime
from enum import Enum
from typing import Union


class TreatmentModel(Enum):
    """Enumeration of supported treatment models."""
    FDA = "FDA"


class InsulinModel:
    """Encapsulates insulin model configuration using setter methods."""

    def __init__(self) -> None:
        self._model: Union[TreatmentModel, None] = None
        self._factor: float = 0.0

    def set_insulin_model(self, model: TreatmentModel) -> None:
        """Set the insulin model and update associated parameters."""
        self._model = model
        if model == TreatmentModel.FDA:
            self._factor = 2.111517

    def get_factor(self) -> float:
        """Return the current model factor."""
        return self._factor

    def get_model(self) -> Union[TreatmentModel, None]:
        """Return the current model."""
        return self._model


def get_timeseries(num_hours: float, five_min: bool = False) -> np.ndarray:
    """
    Get a numpy array filled with values at every 1 minute or 5 minutes for the duration
    num_hours.

    Parameters
    ----------
    num_hours : float
        Number of hours for the time series

    five_min : bool
        Whether to get 5 minute increments

    Returns
    -------
    np.ndarray
        The time series
    """
    minutes_in_model: int = int(num_hours * 60)

    if five_min:
        t: np.ndarray = np.arange(0, minutes_in_model, 5)
    else:
        t = np.arange(0, minutes_in_model, 1)

    return t


def get_figure_filename(
    short_name: str,
    version: str,
    dataset_name: str = "simulated",
    extension: str = "png",
) -> str:
    """
    Get filename according to Data Science governance agreed format:

    <short-name>_<date>_<dataset-name>_<version>.<extension>

    Parameters
    ----------
    short_name : str
        Short description of the figure

    version : str
        Which version of code generated it

    dataset_name : str
        The data used in the figure

    extension : str
        The file extension

    Returns
    -------
    str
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