import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple, Optional
from tidepool_data_science_models.models.icgm_sensor_generator import iCGMSensorGenerator
from tidepool_data_science_models.models.icgm_sensor_generator_functions import (
    create_dataset,
    generate_icgm_sensors,
)


def create_and_plot_true_trace() -> np.ndarray:
    """Create a sine-wave true BG trace and plot it.

    Returns:
        np.ndarray: The true BG trace values.
    """
    true_df, _ = create_dataset(
        kind="sine",
        N=288 * 10,
        min_value=40,
        max_value=400,
        time_interval=5,
        flat_value=np.nan,
        oscillations=5,
        random_seed=0,
    )
    true_bg_trace: np.ndarray = true_df["value"].values
    plt.plot(true_bg_trace)
    plt.show()
    return true_bg_trace


def generate_and_plot_icgm_trace(
    true_bg_trace: np.ndarray,
    number_of_spurious_events_per_10_days: int,
    n_sensors: int = 1,
    random_seed: int = 0,
) -> Tuple[np.ndarray, List]:
    """Generate iCGM sensor traces with given spurious events and plot them.

    Args:
        true_bg_trace: The true blood glucose trace.
        number_of_spurious_events_per_10_days: Number of spurious events per 10 days.
        n_sensors: Number of sensors to generate.
        random_seed: Random seed for reproducibility.

    Returns:
        Tuple of (icgm_trace, ind_sensor_properties).
    """
    dist_params: List[int] = [1, 1, 1, 1]
    icgm_trace, ind_sensor_properties = generate_icgm_sensors(
        true_bg_trace,
        dist_params,
        n_sensors=n_sensors,
        bias_type="percentage_of_value",
        bias_drift_type="none",
        bias_drift_range=[0.85, 1.15],
        bias_drift_oscillations=1,
        noise_coefficient=2.5,
        delay=10,
        number_of_spurious_events_per_10_days=number_of_spurious_events_per_10_days,
        random_seed=random_seed,
    )
    plt.plot(icgm_trace.T)
    plt.show()
    return icgm_trace, ind_sensor_properties


def check_icgm_criteria(
    icgm_traces: np.ndarray, true_bg_trace: np.ndarray
) -> None:
    """Verify iCGM criteria: no false high/low readings.

    Args:
        icgm_traces: Array of iCGM traces (sensors x time).
        true_bg_trace: True blood glucose trace.

    Raises:
        AssertionError: If criteria are violated.
    """
    n_sensors: int = icgm_traces.shape[0]
    for s in range(n_sensors):
        icgm_sensor: np.ndarray = icgm_traces[s, :]
        lt_70_mask: np.ndarray = icgm_sensor < 70
        assert np.sum(true_bg_trace[lt_70_mask] > 180) == 0
        gt_180_mask: np.ndarray = icgm_sensor > 180
        assert np.sum(true_bg_trace[gt_180_mask] < 70) == 0


def test_icgm_fit(
    true_bg_trace: np.ndarray,
    batch_training_size: int,
    max_spurious_events: Optional[int] = None,
) -> None:
    """Test iCGM sensor generator fitting and plot results.

    Args:
        true_bg_trace: The true blood glucose trace.
        batch_training_size: Number of training samples.
        max_spurious_events: Maximum spurious events per 10 days (None for no spurious).
    """
    if max_spurious_events is None:
        sensor_generator: iCGMSensorGenerator = iCGMSensorGenerator(
            batch_training_size=batch_training_size, verbose=True
        )
    else:
        sensor_generator = iCGMSensorGenerator(
            batch_training_size=batch_training_size,
            max_number_of_spurious_events_per_10_days=max_spurious_events,
            verbose=True,
        )
    sensor_generator.fit(true_bg_trace)
    for b in range(batch_training_size):
        plt.plot(true_bg_trace)
        plt.plot(sensor_generator.icgm_traces_used_in_training[b])
        plt.show()


def main() -> None:
    """Run the spurious events demo with visual checks and criteria validation."""
    # Step 1: Create and plot true trace
    true_bg_trace: np.ndarray = create_and_plot_true_trace()

    # Step 2: Zero spurious events
    generate_and_plot_icgm_trace(true_bg_trace, number_of_spurious_events_per_10_days=0)

    # Step 3: One spurious event, varying random seed
    for r in range(10):
        generate_and_plot_icgm_trace(
            true_bg_trace,
            number_of_spurious_events_per_10_days=1,
            random_seed=r,
        )

    # Step 4: Varying number of spurious events, fixed seed
    for r in range(10):
        generate_and_plot_icgm_trace(
            true_bg_trace,
            number_of_spurious_events_per_10_days=r,
            random_seed=0,
        )

    # Step 5: Varying n_sensors and spurious events
    for r in range(10):
        n_sensors: int = r + 1
        icgm_trace, _ = generate_and_plot_icgm_trace(
            true_bg_trace,
            number_of_spurious_events_per_10_days=r,
            n_sensors=n_sensors,
            random_seed=0,
        )

    # Step 6: Check iCGM criteria for last generated traces
    check_icgm_criteria(icgm_trace, true_bg_trace)

    # Step 7: Test fit without spurious events
    test_icgm_fit(true_bg_trace, batch_training_size=30)

    # Step 8: Test fit with spurious events
    test_icgm_fit(true_bg_trace, batch_training_size=30, max_spurious_events=20)

    # Step 9: Check iCGM criteria for the fit with spurious events
    sensor_generator_2: iCGMSensorGenerator = iCGMSensorGenerator(
        batch_training_size=30,
        max_number_of_spurious_events_per_10_days=20,
        verbose=True,
    )
    sensor_generator_2.fit(true_bg_trace)
    icgm_traces: np.ndarray = sensor_generator_2.icgm_traces_used_in_training
    check_icgm_criteria(icgm_traces, true_bg_trace)


if __name__ == "__main__":
    main()