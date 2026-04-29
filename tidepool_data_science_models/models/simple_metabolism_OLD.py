import numpy as np
from typing import Tuple
from tidepool_data_science_models.models.simple_metabolism_model import (
    STEADY_STATE_IOB_FACTOR_FDA,
)


def simple_metabolism_model(
    carb_amount: float = 0.0,
    insulin_amount: float = float('nan'),
    cir: float = 12.5,
    isf: float = 50.0,
) -> Tuple[np.ndarray, np.ndarray, float, float, np.ndarray]:
    """
    Compute an 8 hour long, 5-min interval time series metabolic response
    to insulin and carbs inputs at t0. If insulin is not given, calculate
    carb amount like a bolus calculator.

    Args:
        carb_amount: carb amount at t0 (g)
        insulin_amount: insulin amount at t0 (U)
        cir: carb to insulin ratio (g/U)
        isf: insulin sensitivity factor (mg/dL/U)

    Returns:
        tuple: (
            net_change_in_bg,
            t_5min,
            carb_amount,
            insulin_amount,
            iob_5min
        )
    """
    minutes_in_model = 8 * 60  # 8 hr * 60 minutes/hr

    t = np.arange(0, minutes_in_model, 1)  # in minutes
    t_5min = np.arange(0, minutes_in_model, 5)

    if np.isnan(insulin_amount):
        insulin_amount = carb_amount / cir

    if insulin_amount != 0:
        tau1 = 55
        tau2 = 70
        Kcl = 1

        insulin_equation = (
            insulin_amount
            * (1 / (Kcl * (tau2 - tau1)))
            * (np.exp(-t / tau2) - np.exp(-t / tau1))
        )

        ia = np.cumsum(insulin_equation)
        iob = insulin_amount - ia
        iob_5min = iob[t_5min]
        insulin_effect = -isf * ia
        ie_5min = insulin_effect[t_5min]
        decrease_due_to_insulin_5min = np.append(
            0, ie_5min[1:] - ie_5min[:-1]
        )
    else:
        decrease_due_to_insulin_5min = np.zeros(len(t_5min))
        iob_5min = np.zeros(len(t_5min))

    if carb_amount > 0:
        K = isf / cir
        tau = 42
        theta = 20
        c_t = (
            K
            * carb_amount
            * (1 - np.exp((theta - t) / tau))
            * np.heaviside(t - theta, 1)
        )
        ce_5min = c_t[t_5min]
        increase_due_to_carbs_5min = np.append(
            0, ce_5min[1:] - ce_5min[:-1]
        )
    else:
        increase_due_to_carbs_5min = np.zeros(len(t_5min))

    net_change_in_bg_5min = (
        decrease_due_to_insulin_5min + increase_due_to_carbs_5min
    )

    return net_change_in_bg_5min, t_5min, carb_amount, insulin_amount, iob_5min


def get_iob_from_sbr(sbr_actual: float) -> np.ndarray:
    """
    Compute insulin on board for 8 hours following with the initial condition
    being insulin on board from the scheduled basal rate for 8 hours.

    Parameters
    ----------
    sbr_actual : float
        Scheduled basal rate (U/hr)

    Returns
    -------
    np.ndarray
        Insulin on board over time (U)
    """
    _, _, _, _, iob_sbr = simple_metabolism_model(
        carb_amount=0.0,
        insulin_amount=sbr_actual / 12,
        cir=0.0,
        isf=0.0,
    )

    iob_with_zeros = np.append(iob_sbr, np.zeros(8 * 12))
    iob_matrix = np.tile(iob_with_zeros, (8 * 12, 1)).T

    nrows, ncols = np.shape(iob_matrix)
    for t_pre in np.arange(1, ncols):
        iob_matrix[:, t_pre] = np.roll(iob_matrix[:, t_pre], t_pre)

    iob_sbr_t = np.sum(iob_matrix, axis=1)
    iob_sbr_t = iob_sbr_t[95:-1]

    return iob_sbr_t


def get_steady_state_iob_from_sbr(sbr: float) -> float:
    """
    Get the steady state insulin on board for a given scheduled basal rate.
    This is the iob once the basal insulin stacking and metabolism clearing
    reach equilibrium.

    Parameters
    ----------
    sbr : float
        Scheduled basal rate (U/hr)

    Returns
    -------
    float
        Steady state insulin on board (U)
    """
    return sbr * STEADY_STATE_IOB_FACTOR_FDA