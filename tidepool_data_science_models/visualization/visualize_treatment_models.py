from typing import Type, Optional
import os
import matplotlib.pyplot as plt
import matplotlib.style as style

from tidepool_data_science_models.models.treatment_models import (
    PalermInsulinModel,
    CesconCarbModel,
    TreatmentModel,
)
from tidepool_data_science_models.utils import get_timeseries, get_figure_filename

style.use("seaborn-poster")
style.use("ggplot")

figures_path = os.path.join(os.getcwd(), "../../reports/figures")


class ModelPlotter:
    """Encapsulates plotting of insulin and carb models with configurable model types."""

    def __init__(self) -> None:
        self._insulin_model_class: Optional[Type[TreatmentModel]] = None
        self._carb_model_class: Optional[Type[TreatmentModel]] = None

    def set_insulin_model(self, model: Type[TreatmentModel]) -> None:
        """Set the insulin model class to use for plotting."""
        self._insulin_model_class = model

    def set_carb_model(self, model: Type[TreatmentModel]) -> None:
        """Set the carb model class to use for plotting."""
        self._carb_model_class = model

    def plot_insulin_models(
        self,
        isf: float,
        cir: float,
        num_hours: float,
        insulin_amount: float,
        save_plot: bool = False,
    ) -> None:
        """Plot blood glucose response for the configured insulin model."""
        if self._insulin_model_class is None:
            raise ValueError("Insulin model not set. Call set_insulin_model first.")

        plt.figure()
        model = self._insulin_model_class(isf=isf, cir=cir)
        t, delta_bg, bg, iob = model.run(
            num_hours=num_hours, insulin_amount=insulin_amount, five_min=True
        )
        plt.plot(t, bg, label=model.get_name())

        plt.ylabel("Blood Glucose (mg/dL)")
        plt.xlabel("Time (min)")
        plt.title(
            "Example Blood Glucose Response for Supported Insulin Models\n"
            "Insulin Amount={} U, ISF={} mg/dL / U".format(insulin_amount, isf)
        )
        plt.legend()

        if save_plot:
            figure_name = get_figure_filename(
                short_name="Insulin_Models_Plot",
                dataset_name="Simulated",
                version="v0.1",
                extension="png",
            )
            plt.savefig(os.path.join(figures_path, figure_name))

    def plot_carb_models(
        self,
        isf: float,
        cir: float,
        num_hours: float,
        carb_amount: float,
        save_plot: bool = False,
    ) -> None:
        """Plot blood glucose response for the configured carb model."""
        if self._carb_model_class is None:
            raise ValueError("Carb model not set. Call set_carb_model first.")

        plt.figure()
        model = self._carb_model_class(isf=isf, cir=cir)
        t, delta_bg, bg = model.run(
            num_hours=num_hours, carb_amount=carb_amount, five_min=True
        )
        plt.plot(t, bg, label=model.get_name())

        plt.ylabel("Blood Glucose (mg/dL)")
        plt.xlabel("Time (min)")
        plt.title(
            "Example Blood Glucose Response for Supported Carb Models\n"
            "Carb Amount={} g, CIR={} g/U".format(carb_amount, cir)
        )
        plt.legend()

        if save_plot:
            figure_name = get_figure_filename(
                short_name="Carb_Models_Plot",
                dataset_name="Simulated",
                version="v0.1",
                extension="png",
            )
            plt.savefig(os.path.join(figures_path, figure_name))

        plt.show()


if __name__ == "__main__":
    insulin_amount = 1.0
    carb_amount = 10.0
    isf = 100
    cir = 10
    num_hours = 8
    save_plot = True

    plotter = ModelPlotter()
    plotter.set_insulin_model(PalermInsulinModel)
    plotter.set_carb_model(CesconCarbModel)

    plotter.plot_insulin_models(
        isf=isf,
        cir=cir,
        num_hours=num_hours,
        insulin_amount=insulin_amount,
        save_plot=save_plot,
    )

    plotter.plot_carb_models(
        isf=isf,
        cir=cir,
        num_hours=num_hours,
        carb_amount=carb_amount,
        save_plot=save_plot,
    )