"""Utility functions for SaMD time series and file naming."""

import datetime
import numpy as np

# Some constants
STEADY_STATE_IOB_FACTOR_FDA: float = 2.111517
MINUTES_PER_HOUR: int = 60

# Small value for non-exact comparisons
EPSILON_TEST: float = 1e-5

# a value close to zero to check unit insulin decays
INSULIN_DECAY_8HR_EPSILON: float = 1e-2


def get_timeseries(num_hours: float, five_min: bool = False) -> np.ndarray:
    """
    Get a numpy array filled with values at every 1 minute or 5 minutes
    for the duration num_hours.

    Parameters
    ----------
    num_hours : float
        Number of hours for the time series.
    five_min : bool, optional
        Whether to get 5 minute increments (default is False).

    Returns
    -------
    np.ndarray
        The time series.
    """
    minutes_in_model: int = int(num_hours * MINUTES_PER_HOUR)

    if five_min:
        t: np.ndarray = np.arange(0, minutes_in_model, 5)  # every 5 minutes
    else:
        t: np.ndarray = np.arange(0, minutes_in_model, 1)  # in minutes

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
        The figure name.
    """
    date_str: str = datetime.datetime.now().strftime("%Y-%m-%d_%H:%M-%p")
    return (
        f"{short_name}_{date_str}_{version}_{dataset_name}.{extension}"
    )