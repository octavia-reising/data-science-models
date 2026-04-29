from typing import Dict, Optional, Tuple, Union

import numpy as np

from tidepool_data_science_models.utils import (
    MINUTES_PER_HOUR,
    STEADY_STATE_IOB_FACTOR_FDA,
    get_timeseries,
)
from tidepool_data_science_models.models.treatment_models import (
    PalermInsulinModel,
    CesconCarbModel,
    Type2InsulinModel,
)


class SimpleMetabolismModel:
    """
    A class with modular ability to run different insulin and carb algorithms
    for modeling metabolism of insulin and carbs in the body.
    """

    def __init__(
        self,
        insulin_sensitivity_factor: float,
        carb_insulin_ratio: float,
        glucose_sensitivity_factor: float = 0,
        basal_blood_glucose: float = 100,
        insulin_production_rate: float = 0,
        insulin_model_name: str = "palerm",
        carb_model_name: str = "cescon",
        type2_insulin_model_name: str = "t2_insulin",
        patient_insulin_type: str = "rapid_acting_adult",
    ) -> None:
        """
        Parameters
        ----------
        insulin_sensitivity_factor: float
            How many mg/dL are reduced by 1 unit of insulin, units: mg/dL / U
        carb_insulin_ratio: float
            How many g carbs are offset by 1 unit of insulin, units: g / U
        glucose_sensitivity_factor: float
            How many units of pancreatic insulin are released by blood glucose
            1 mg/dL over basal, units: U / mg/dL
        basal_blood_glucose: float
            The blood glucose level above which the pancreas model releases
            insulin, units mg/dL
        insulin_production_rate: float
            The basal amount of insulin produced by the pancreas
        insulin_model_name: str
            Name of the insulin model to use
        carb_model_name: str
            Name of the carb model to use
        type2_insulin_model_name: str
            Name of the type 2 insulin model to use
        patient_insulin_type: str
            The actual insulin type the patient's body responds to
            (e.g., "rapid_acting_adult", "glargine", "fiasp")
        """
        self._cir = carb_insulin_ratio
        self._isf = insulin_sensitivity_factor
        self._gsf = glucose_sensitivity_factor
        self._bsr = basal_blood_glucose
        self._ipr = insulin_production_rate

        self.insulin_model = self._create_insulin_model(
            insulin_model_name, patient_insulin_type
        )
        self.carb_model = self._create_carb_model(carb_model_name)
        self.type2_insulin_model = self._create_type2_insulin_model(
            type2_insulin_model_name
        )

    def _create_insulin_model(
        self, model_name: str, patient_insulin_type: str
    ) -> PalermInsulinModel:
        """Create and return the appropriate insulin model."""
        if model_name.lower() == "palerm":
            tau_params = self._get_tau_params_for_insulin_type(patient_insulin_type)
            return PalermInsulinModel(
                isf=self._isf,
                cir=self._cir,
                tau1=tau_params["tau1"],
                tau2=tau_params["tau2"],
            )
        raise ValueError(f"{model_name} not a recognized insulin model.")

    def _create_carb_model(self, model_name: str) -> CesconCarbModel:
        """Create and return the appropriate carb model."""
        if model_name.lower() == "cescon":
            return CesconCarbModel(isf=self._isf, cir=self._cir)
        raise ValueError(f"{model_name} not a recognized carb model.")

    def _create_type2_insulin_model(self, model_name: str) -> Type2InsulinModel:
        """Create and return the appropriate type 2 insulin model."""
        if model_name.lower() == "t2_insulin":
            return Type2InsulinModel(
                isf=self._isf,
                gsf=self._gsf,
                bbg=self._bsr,
                ipr=self._ipr,
            )
        raise ValueError(f"{model_name} not a recognized pancreas model.")

    def _get_tau_params_for_insulin_type(
        self, insulin_type: str
    ) -> Dict[str, int]:
        """
        Map insulin types to appropriate tau1/tau2 parameters for
        PalermInsulinModel.

        Parameters
        ----------
        insulin_type : str
            The insulin type (e.g., "rapid_acting_adult", "glargine")

        Returns
        -------
        dict
            Dictionary with "tau1" and "tau2" keys
        """
        tau_mapping: Dict[str, Dict[str, int]] = {
            "novolog": {"tau1": 55, "tau2": 70},
            "rapid_acting_adult": {"tau1": 55, "tau2": 70},
            "rapid_acting_child": {"tau1": 50, "tau2": 65},
            "fiasp": {"tau1": 35, "tau2": 45},
            "theoretical_fast_1": {"tau1": 20, "tau2": 25},
            "theoretical_fast_2": {"tau1": 20, "tau2": 25},
            "theoretical_fast_3": {"tau1": 20, "tau2": 25},
            "theoretical_fast_4": {"tau1": 20, "tau2": 25},
            "theoretical_fast_5": {"tau1": 15, "tau2": 20},
            "regular": {"tau1": 85, "tau2": 110},
            "u500": {"tau1": 90, "tau2": 120},
            "nph": {"tau1": 150, "tau2": 200},
            "glargine": {"tau1": 300, "tau2": 400},
            "degludec": {"tau1": 400, "tau2": 500},
        }

        if insulin_type not in tau_mapping:
            print(
                f"Warning: Unknown insulin type '{insulin_type}', "
                "using rapid_acting_adult defaults"
            )
            return {"tau1": 55, "tau2": 70}

        return tau_mapping[insulin_type]

    def _compute_insulin_amount(
        self, carb_amount: float, insulin_amount: float
    ) -> float:
        """Compute insulin amount if not provided, else return given value."""
        if np.isnan(insulin_amount):
            return carb_amount / self._cir
        return insulin_amount

    def _apply_insulin_effect(
        self,
        insulin_amount: float,
        num_hours: float,
        five_min: bool,
        combined_delta_bg: np.ndarray,
        iob: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Apply insulin effect to combined delta bg and iob."""
        if insulin_amount == 0:
            return combined_delta_bg, iob, np.array([])
        t_min, bg_delta_insulin, _, iob = self.insulin_model.run(
            num_hours, insulin_amount=insulin_amount, five_min=five_min
        )
        combined_delta_bg += bg_delta_insulin
        return combined_delta_bg, iob, t_min

    def _apply_carb_effect(
        self,
        carb_amount: float,
        carb_absorb_minutes: float,
        num_hours: float,
        five_min: bool,
        combined_delta_bg: np.ndarray,
        t_min: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Apply carb effect to combined delta bg."""
        if carb_amount <= 0:
            return combined_delta_bg, t_min
        t_min, bg_delta_carb, _ = self.carb_model.run(
            num_hours,
            carb_amount=carb_amount,
            carb_absorb_minutes=carb_absorb_minutes,
            five_min=five_min,
        )
        combined_delta_bg += bg_delta_carb
        return combined_delta_bg, t_min

    def _apply_endogenous_effect(
        self,
        blood_glucose: float,
        num_hours: float,
        five_min: bool,
        combined_delta_bg: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Apply endogenous insulin effect and return ei."""
        t_min, bg_delta_t2, ei = self.type2_insulin_model.run(
            num_hours, blood_glucose=blood_glucose, five_min=five_min
        )
        combined_delta_bg += bg_delta_t2
        return combined_delta_bg, ei

    def run(
        self,
        carb_amount: float,
        carb_absorb_minutes: float = 180,
        blood_glucose: Optional[float] = None,
        insulin_amount: float = np.nan,
        num_hours: float = 8,
        five_min: bool = True,
    ) -> Union[
        Tuple[np.ndarray, np.ndarray, float, np.ndarray],
        Tuple[np.ndarray, np.ndarray, float, np.ndarray, np.ndarray],
    ]:
        """
        Compute a num_hours long, 5-min interval time series metabolic
        response to insulin and carbs inputs at t0 and the current blood
        glucose value. Carbs and insulin can be either zero or non-zero.

        If insulin is not given, the amount is automatically determined by
        the carb input using bolus wizard logic.

        Parameters
        ----------
        carb_amount: float
            Amount of carbs
        insulin_amount: float
            Amount of insulin, if not given is calculated based on carb_amount
        carb_absorb_minutes: float
            Duration over which carbs are absorbed, units: minutes
        blood_glucose: float
            Current blood glucose level, units: mg/dL
        num_hours: float
            Number of hours to run the simulation past t0
        five_min: bool
            Where to use 5 minute subsampling, if False default is 1 minute

        Returns
        -------
        (np.array, np.array, float, np.array)
            combined_delta_bg - The delta bg as a result of input insulin
                and carbs
            t_min - time series that matches the simulation outputs
            insulin_amount - Input insulin or insulin computed from carbs
                if np.nan is passed in
            iob - The insulin on board
            (optional) ei - The endogenous insulin if blood_glucose is
                provided
        """
        self._validate_run_inputs(num_hours, carb_amount)

        insulin_amount = self._compute_insulin_amount(carb_amount, insulin_amount)

        sim_data_len = self._compute_sim_data_len(num_hours, five_min)

        combined_delta_bg = np.zeros(sim_data_len)
        iob = np.zeros(sim_data_len)
        t_min = np.array([])

        combined_delta_bg, iob, t_min = self._apply_insulin_effect(
            insulin_amount, num_hours, five_min, combined_delta_bg, iob
        )

        combined_delta_bg, t_min = self._apply_carb_effect(
            carb_amount, carb_absorb_minutes, num_hours, five_min,
            combined_delta_bg, t_min
        )

        if blood_glucose is not None:
            combined_delta_bg, ei = self._apply_endogenous_effect(
                blood_glucose, num_hours, five_min, combined_delta_bg
            )
            return combined_delta_bg, t_min, insulin_amount, iob, ei

        return combined_delta_bg, t_min, insulin_amount, iob

    @staticmethod
    def _validate_run_inputs(num_hours: float, carb_amount: float) -> None:
        """Validate input parameters for the run method."""
        if num_hours < 0:
            raise ValueError(
                "Number of hours for simulation can't be negative."
            )
        if num_hours > 24:
            raise ValueError(
                "Number of hours for simulation can't be more than 24."
            )
        if carb_amount < 0:
            raise ValueError("Carbs must be greater than zero.")

    @staticmethod
    def _compute_sim_data_len(num_hours: float, five_min: bool) -> int:
        """Compute the length of the simulation data array."""
        sim_data_len = num_hours * MINUTES_PER_HOUR
        if five_min:
            sim_data_len = int(sim_data_len / 5)
        return sim_data_len

    def get_iob_from_sbr(self, sbr_actual: float) -> np.ndarray:
        """
        Compute insulin on board due to the assumption that the schedule
        basal rate (sbr) has been active for at least N_pre hours (8 hours
        here) prior to the start of the simulation. The effect of the insulin
        due to the sbr prior to the start of the simulation results in an
        initial amount of insulin on board every 5 minutes over the following
        N_post hours (8 hours again).

        Parameters
        ----------
        sbr_actual: float
            The scheduled basal rate

        Returns
        -------
        np.array
            The insulin on board every five minutes for 8 hours
        """
        num_hours_pre_t0 = 8
        num_hours_post_t0 = 8
        minutes_per_pump_pulse = 5

        num_basal_pulses_per_hour = int(
            MINUTES_PER_HOUR / minutes_per_pump_pulse
        )

        basal_amount_per_5min = sbr_actual / num_basal_pulses_per_hour

        _, _, _, iob_t = self.insulin_model.run(
            num_hours_pre_t0, insulin_amount=basal_amount_per_5min, five_min=True
        )

        iob_with_zeros = np.append(
            iob_t, np.zeros(num_hours_post_t0 * num_basal_pulses_per_hour)
        )

        iob_matrix = np.tile(
            iob_with_zeros, (num_hours_post_t0 * num_basal_pulses_per_hour, 1)
        ).T

        nrows, ncols = np.shape(iob_matrix)
        for t_pre in np.arange(1, ncols):
            iob_matrix[:, t_pre] = np.roll(iob_matrix[:, t_pre], t_pre)

        if iob_matrix[0, -1] != 0.0:
            raise ValueError(
                "Algorithm expects zeros in the upper right triangle. "
                "Please review."
            )

        iob_sbr_t = np.sum(iob_matrix, axis=1)

        slice_index = int(
            (num_hours_post_t0 * MINUTES_PER_HOUR / minutes_per_pump_pulse) - 1
        )
        iob_sbr_t = iob_sbr_t[slice_index:-1]

        return iob_sbr_t

    def get_steady_state_iob_from_sbr(
        self, sbr: float, use_fda_submission_constant: bool = True
    ) -> float:
        """
        Get the scalar amount of insulin that is the steady state insulin
        on board for a given scheduled basal rate.

        Parameters
        ----------
        sbr: float
            The scheduled basal rate
        use_fda_submission_constant: bool
            Whether to use the constant multiplier determined from the FDA
            risk analysis or to compute it from the internal insulin curves.

        Returns
        -------
        float
            The steady state insulin
        """
        if use_fda_submission_constant:
            steady_state_iob = sbr * STEADY_STATE_IOB_FACTOR_FDA
        else:
            iob_t_sbr_activity = self.get_iob_from_sbr(sbr)
            steady_state_iob = iob_t_sbr_activity[0]

        return steady_state_iob