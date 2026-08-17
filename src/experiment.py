from pathlib import Path

from src.burgers_solver import (
    save_results,
    solve_burgers,
)
from src.create_prediction import (
    create_coarse_prediction,
    save_prediction,
)
from src.experiment_store import (
    begin_run,
    complete_run,
    fail_run,
)
from src.schemas import SimulationConfig


def move_generated_file(
    source: Path,
    destination: Path,
) -> None:
    """Move a generated file into its organized location."""

    if not source.exists():
        raise FileNotFoundError(
            f"Expected generated file was not found: {source}"
        )

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    source.replace(destination)


def run_burgers_experiment(
    config: SimulationConfig,
    coarse_n_x: int = 64,
    artifact_root: str = "artifacts",
) -> dict:
    """Run and register a complete Burgers experiment."""

    # Create the temporary experiment folder and metadata.
    run_context = begin_run(
        config=config,
        coarse_n_x=coarse_n_x,
        artifact_root=artifact_root,
    )

    temporary_root = (
        run_context.temporary_directory
    )

    try:
        # Step 1: Generate the fine-grid reference solution.
        (
            reference_x,
            reference_times,
            reference_solutions,
        ) = solve_burgers(config=config)

        save_results(
            reference_x,
            reference_times,
            reference_solutions,
            config=config,
            output_directory=str(temporary_root),
        )

        temporary_reference_file = (
            temporary_root
            / "burgers_reference.npz"
        )

        # Step 2: Generate the coarse model-like prediction.
        (
            prediction_x,
            prediction_times,
            predictions,
        ) = create_coarse_prediction(
            reference_file=str(
                temporary_reference_file
            ),
            coarse_n_x=coarse_n_x,
        )

        save_prediction(
            prediction_x,
            prediction_times,
            predictions,
            coarse_n_x=coarse_n_x,
            reference_file=str(
                temporary_reference_file
            ),
            output_directory=str(temporary_root),
        )

        # Step 3: Move generated files into organized subfolders.
        move_generated_file(
            temporary_root
            / "burgers_reference.npz",
            run_context.data_directory
            / "reference.npz",
        )

        move_generated_file(
            temporary_root
            / "burgers_prediction.npz",
            run_context.data_directory
            / "prediction.npz",
        )

        move_generated_file(
            temporary_root
            / "burgers_reference.png",
            run_context.plots_directory
            / "reference.png",
        )

        move_generated_file(
            temporary_root
            / "reference_vs_prediction.png",
            run_context.plots_directory
            / "reference_vs_prediction.png",
        )

    except Exception as error:
        failed_directory = fail_run(
            run_context,
            error,
        )

        raise RuntimeError(
            f"Experiment {run_context.run_id} failed. "
            f"Failure information was saved to "
            f"{failed_directory}."
        ) from error

    # Only completed experiments are moved into artifacts/runs.
    final_directory = complete_run(
        run_context
    )

    return {
        "status": "success",
        "run_id": run_context.run_id,
        "run_directory": str(final_directory),
        "configuration": config.model_dump(
            mode="json"
        ),
        "reference_grid_size": config.n_x,
        "prediction_grid_size": coarse_n_x,
        "reference_shape": list(
            reference_solutions.shape
        ),
        "prediction_shape": list(
            predictions.shape
        ),
        "files": {
            "config": str(
                final_directory / "config.json"
            ),
            "manifest": str(
                final_directory / "manifest.json"
            ),
            "reference": str(
                final_directory
                / "data"
                / "reference.npz"
            ),
            "prediction": str(
                final_directory
                / "data"
                / "prediction.npz"
            ),
            "reference_plot": str(
                final_directory
                / "plots"
                / "reference.png"
            ),
            "comparison_plot": str(
                final_directory
                / "plots"
                / "reference_vs_prediction.png"
            ),
        },
    }