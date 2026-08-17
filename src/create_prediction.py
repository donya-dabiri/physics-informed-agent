from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from src.burgers_solver import solve_burgers
from src.schemas import SimulationConfig


def load_saved_configuration(
    data: np.lib.npyio.NpzFile,
) -> SimulationConfig:
    """Load and validate configuration metadata from an NPZ file."""

    if "configuration" not in data.files:
        raise ValueError(
            "The reference dataset has no configuration metadata. "
            "Run python -m src.burgers_solver again."
        )

    configuration_json = str(
        data["configuration"].item()
    )

    return SimulationConfig.model_validate_json(
        configuration_json
    )


def create_coarse_prediction(
    reference_file: str = "artifacts/burgers_reference.npz",
    coarse_n_x: int = 64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create an imperfect prediction on a coarser grid."""

    with np.load(reference_file) as reference_data:
        reference_x = reference_data["x"].copy()
        reference_times = reference_data["times"].copy()

        reference_config = load_saved_configuration(
            reference_data
        )

    # Use the same experiment, changing only the grid resolution.
    prediction_configuration_data = (
        reference_config.model_dump()
    )
    prediction_configuration_data["n_x"] = coarse_n_x

    prediction_config = SimulationConfig(
        **prediction_configuration_data
    )

    coarse_x, coarse_times, coarse_solutions = (
        solve_burgers(config=prediction_config)
    )

    predictions = np.empty(
        (len(reference_times), len(reference_x))
    )

    # Add one periodic endpoint for interpolation.
    periodic_x = np.append(
        coarse_x,
        reference_config.x_max,
    )

    for index, coarse_solution in enumerate(
        coarse_solutions
    ):
        periodic_solution = np.append(
            coarse_solution,
            coarse_solution[0],
        )

        predictions[index] = np.interp(
            reference_x,
            periodic_x,
            periodic_solution,
        )

    return reference_x, coarse_times, predictions


def save_prediction(
    x: np.ndarray,
    times: np.ndarray,
    predictions: np.ndarray,
    coarse_n_x: int = 64,
    reference_file: str = "artifacts/burgers_reference.npz",
    output_directory: str = "artifacts",
) -> None:
    """Save prediction data, metadata, and comparison plot."""

    output_path = Path(output_directory)
    output_path.mkdir(parents=True, exist_ok=True)

    with np.load(reference_file) as reference_data:
        reference_solutions = (
            reference_data["solutions"].copy()
        )

        reference_config = load_saved_configuration(
            reference_data
        )

    np.savez(
        output_path / "burgers_prediction.npz",
        x=x,
        times=times,
        predictions=predictions,
        configuration=reference_config.model_dump_json(),
        prediction_n_x=coarse_n_x,
    )

    final_index = -1

    plt.figure(figsize=(8, 5))

    plt.plot(
        x,
        reference_solutions[final_index],
        label="Reference",
        linewidth=2,
    )

    plt.plot(
        x,
        predictions[final_index],
        "--",
        label=f"Coarse prediction (n_x={coarse_n_x})",
        linewidth=2,
    )

    plt.xlabel("x")
    plt.ylabel("u(x, t)")

    plt.title(
        "Reference vs prediction at "
        f"t = {times[final_index]:.2f}"
    )

    plt.legend()
    plt.tight_layout()

    plt.savefig(
        output_path / "reference_vs_prediction.png",
        dpi=200,
    )
    plt.close()


if __name__ == "__main__":
    coarse_grid_size = 64

    x_values, time_values, prediction_values = (
        create_coarse_prediction(
            coarse_n_x=coarse_grid_size
        )
    )

    save_prediction(
        x_values,
        time_values,
        prediction_values,
        coarse_n_x=coarse_grid_size,
    )

    print(
        "Prediction saved to "
        "artifacts/burgers_prediction.npz"
    )
    print(
        "Comparison saved to "
        "artifacts/reference_vs_prediction.png"
    )
    print(
        f"Prediction shape: "
        f"{prediction_values.shape}"
    )
    print(
        f"Coarse grid size: {coarse_grid_size}"
    )