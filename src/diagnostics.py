import json
from pathlib import Path
from typing import Literal

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from src.experiment_store import resolve_run_directory


def get_run_paths(
    run_id: str | None = None,
) -> tuple[Path, Path, Path]:
    """Find the files belonging to a registered experiment.

    If run_id is None, the latest successful run is selected.
    """
    run_directory = Path(resolve_run_directory(run_id))

    reference_file = (
        run_directory / "data" / "reference.npz"
    )
    prediction_file = (
        run_directory / "data" / "prediction.npz"
    )
    config_file = run_directory / "config.json"

    missing_files = [
        str(path)
        for path in [
            reference_file,
            prediction_file,
            config_file,
        ]
        if not path.exists()
    ]

    if missing_files:
        raise FileNotFoundError(
            "The selected run is missing required files: "
            + ", ".join(missing_files)
        )

    return run_directory, reference_file, prediction_file


def load_results(
    run_id: str | None = None,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Load reference and prediction data from one run."""
    (
        _,
        reference_file,
        prediction_file,
    ) = get_run_paths(run_id)

    with np.load(reference_file) as reference_data:
        x = reference_data["x"].copy()
        times = reference_data["times"].copy()
        reference = reference_data["solutions"].copy()

    with np.load(prediction_file) as prediction_data:
        prediction_x = prediction_data["x"].copy()
        prediction_times = prediction_data["times"].copy()
        prediction = prediction_data["predictions"].copy()

    if reference.shape != prediction.shape:
        raise ValueError(
            "Reference and prediction shapes do not match."
        )

    if reference.shape != (len(times), len(x)):
        raise ValueError(
            "Reference shape does not match its x and time grids."
        )

    if not np.allclose(x, prediction_x):
        raise ValueError(
            "Reference and prediction spatial grids do not match."
        )

    if not np.allclose(times, prediction_times):
        raise ValueError(
            "Reference and prediction time grids do not match."
        )

    arrays = [x, times, reference, prediction]

    if not all(np.all(np.isfinite(array)) for array in arrays):
        raise ValueError(
            "The selected run contains NaN or infinite values."
        )

    if len(x) < 3 or len(times) < 3:
        raise ValueError(
            "At least three spatial points and three time "
            "snapshots are required."
        )

    return x, times, reference, prediction


def load_configuration(
    run_id: str | None = None,
) -> dict:
    """Load the configuration used for an experiment."""
    run_directory = Path(resolve_run_directory(run_id))
    config_file = run_directory / "config.json"

    if not config_file.exists():
        raise FileNotFoundError(
            f"Configuration not found: {config_file}"
        )

    with config_file.open("r", encoding="utf-8") as file:
        return json.load(file)


def calculate_error_metrics(
    run_id: str | None = None,
) -> dict[str, float]:
    """Calculate prediction-error statistics."""
    _, _, reference, prediction = load_results(run_id)

    error = prediction - reference

    return {
        "global_rmse": float(
            np.sqrt(np.mean(error**2))
        ),
        "mean_absolute_error": float(
            np.mean(np.abs(error))
        ),
        "maximum_absolute_error": float(
            np.max(np.abs(error))
        ),
        "final_time_rmse": float(
            np.sqrt(np.mean(error[-1] ** 2))
        ),
    }


def find_worst_time(
    run_id: str | None = None,
) -> dict[str, float | int]:
    """Find the time snapshot with the largest RMSE."""
    _, times, reference, prediction = load_results(run_id)

    error = prediction - reference
    rmse_by_time = np.sqrt(
        np.mean(error**2, axis=1)
    )

    worst_index = int(np.argmax(rmse_by_time))

    return {
        "time_index": worst_index,
        "time": float(times[worst_index]),
        "rmse": float(rmse_by_time[worst_index]),
        "maximum_absolute_error": float(
            np.max(np.abs(error[worst_index]))
        ),
    }


def calculate_physics_residual(
    field: Literal["reference", "prediction"] = "prediction",
    run_id: str | None = None,
) -> dict[str, float | str | int]:
    """Estimate the Burgers-equation residual.

    Residual:
        r = u_t + u*u_x - viscosity*u_xx
    """
    x, times, reference, prediction = load_results(run_id)
    configuration = load_configuration(run_id)

    viscosity = float(
        configuration["simulation"]["viscosity"]
        )

    if field == "reference":
        values = reference
    elif field == "prediction":
        values = prediction
    else:
        raise ValueError(
            "field must be 'reference' or 'prediction'."
        )

    dx_values = np.diff(x)
    dt_values = np.diff(times)

    if not np.allclose(dx_values, dx_values[0]):
        raise ValueError(
            "Physics residual currently requires a uniform "
            "spatial grid."
        )

    if not np.allclose(dt_values, dt_values[0]):
        raise ValueError(
            "Physics residual currently requires uniformly "
            "spaced snapshots."
        )

    dx = float(dx_values[0])
    dt = float(dt_values[0])

    # Central difference in time.
    # The first and final snapshots are excluded.
    u_t = (
        values[2:] - values[:-2]
    ) / (2.0 * dt)

    u_middle = values[1:-1]

    # Periodic central differences in space.
    u_x = (
        np.roll(u_middle, -1, axis=1)
        - np.roll(u_middle, 1, axis=1)
    ) / (2.0 * dx)

    u_xx = (
        np.roll(u_middle, -1, axis=1)
        - 2.0 * u_middle
        + np.roll(u_middle, 1, axis=1)
    ) / dx**2

    residual = (
        u_t
        + u_middle * u_x
        - viscosity * u_xx
    )

    return {
        "field": field,
        "viscosity_used": viscosity,
        "time_snapshots_used": int(len(times) - 2),
        "residual_rmse": float(
            np.sqrt(np.mean(residual**2))
        ),
        "mean_absolute_residual": float(
            np.mean(np.abs(residual))
        ),
        "maximum_absolute_residual": float(
            np.max(np.abs(residual))
        ),
    }


def create_error_plot(
    run_id: str | None = None,
) -> str:
    """Create an RMSE-over-time plot inside the run folder."""
    run_directory = Path(resolve_run_directory(run_id))
    _, times, reference, prediction = load_results(run_id)

    error = prediction - reference
    rmse_by_time = np.sqrt(
        np.mean(error**2, axis=1)
    )

    plot_directory = run_directory / "plots"
    plot_directory.mkdir(parents=True, exist_ok=True)

    output_file = plot_directory / "rmse_by_time.png"

    plt.figure(figsize=(7, 4))
    plt.plot(times, rmse_by_time, marker="o")
    plt.xlabel("Time")
    plt.ylabel("RMSE")
    plt.title("Prediction error over time")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_file, dpi=200)
    plt.close()

    return str(output_file)


def create_diagnostics_report(
    run_id: str | None = None,
) -> dict:
    """Calculate and save all diagnostics for one run."""
    run_directory = Path(resolve_run_directory(run_id))

    report = {
        "run_id": run_directory.name,
        "configuration": load_configuration(run_id),
        "error_metrics": calculate_error_metrics(run_id),
        "worst_time": find_worst_time(run_id),
        "prediction_physics_residual":
            calculate_physics_residual(
                "prediction",
                run_id,
            ),
        "reference_physics_residual":
            calculate_physics_residual(
                "reference",
                run_id,
            ),
        "rmse_plot": create_error_plot(run_id),
    }

    diagnostics_directory = (
        run_directory / "diagnostics"
    )
    diagnostics_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_file = (
        diagnostics_directory / "metrics.json"
    )

    with report_file.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)

    report["report_file"] = str(report_file)

    return report


if __name__ == "__main__":
    report = create_diagnostics_report()

    print(f"Run ID: {report['run_id']}")

    print("\nError metrics:")
    print(
        json.dumps(
            report["error_metrics"],
            indent=2,
        )
    )

    print("\nWorst time:")
    print(
        json.dumps(
            report["worst_time"],
            indent=2,
        )
    )

    print("\nPrediction physics residual:")
    print(
        json.dumps(
            report["prediction_physics_residual"],
            indent=2,
        )
    )

    print("\nReference physics residual:")
    print(
        json.dumps(
            report["reference_physics_residual"],
            indent=2,
        )
    )

    print(
        "\nRMSE plot saved to "
        f"{report['rmse_plot']}"
    )
    print(
        "Diagnostics report saved to "
        f"{report['report_file']}"
    )