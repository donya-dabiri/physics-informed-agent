import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from src.schemas import SimulationConfig


DEFAULT_ARTIFACT_ROOT = Path("artifacts")


@dataclass(frozen=True)
class RunContext:
    """Paths and metadata for one experiment run."""

    run_id: str
    created_at: str
    config: SimulationConfig
    coarse_n_x: int
    artifact_root: Path
    temporary_directory: Path
    final_directory: Path

    @property
    def data_directory(self) -> Path:
        return self.temporary_directory / "data"

    @property
    def plots_directory(self) -> Path:
        return self.temporary_directory / "plots"

    @property
    def diagnostics_directory(self) -> Path:
        return self.temporary_directory / "diagnostics"


def write_json(
    path: Path,
    data: dict,
) -> None:
    """Write formatted JSON to a file."""

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        json.dumps(
            data,
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )


def read_json(path: Path) -> dict:
    """Read a JSON file."""

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def generate_run_id(
    config: SimulationConfig,
) -> str:
    """Generate a unique, readable experiment identifier."""

    timestamp = datetime.now(
        timezone.utc
    ).strftime("%Y%m%d_%H%M%S")

    random_suffix = uuid4().hex[:6]

    return (
        f"{timestamp}_"
        f"{config.initial_condition}_"
        f"{random_suffix}"
    )


def begin_run(
    config: SimulationConfig,
    coarse_n_x: int,
    artifact_root: str | Path = DEFAULT_ARTIFACT_ROOT,
) -> RunContext:
    """Create a temporary folder for a new experiment."""

    if coarse_n_x < 32:
        raise ValueError(
            "coarse_n_x must be at least 32."
        )

    if coarse_n_x >= config.n_x:
        raise ValueError(
            "coarse_n_x must be smaller than "
            "the reference grid size."
        )

    root = Path(artifact_root)
    runs_directory = root / "runs"

    runs_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    run_id = generate_run_id(config)

    temporary_directory = (
        runs_directory / f".tmp_{run_id}"
    )

    final_directory = runs_directory / run_id

    if (
        temporary_directory.exists()
        or final_directory.exists()
    ):
        raise FileExistsError(
            f"Run already exists: {run_id}"
        )

    temporary_directory.mkdir()

    context = RunContext(
        run_id=run_id,
        created_at=datetime.now(
            timezone.utc
        ).isoformat(),
        config=config,
        coarse_n_x=coarse_n_x,
        artifact_root=root,
        temporary_directory=temporary_directory,
        final_directory=final_directory,
    )

    context.data_directory.mkdir()
    context.plots_directory.mkdir()
    context.diagnostics_directory.mkdir()

    configuration = {
        "simulation": config.model_dump(
            mode="json"
        ),
        "prediction": {
            "method": "coarse_solver",
            "n_x": coarse_n_x,
        },
    }

    write_json(
        temporary_directory / "config.json",
        configuration,
    )

    manifest = {
        "run_id": run_id,
        "status": "running",
        "created_at": context.created_at,
        "completed_at": None,
        "failed_at": None,
        "equation": "1D viscous Burgers",
        "files": {
            "config": "config.json",
            "reference": "data/reference.npz",
            "prediction": "data/prediction.npz",
            "reference_plot": "plots/reference.png",
            "comparison_plot": (
                "plots/reference_vs_prediction.png"
            ),
            "metrics": "diagnostics/metrics.json",
            "rmse_plot": "plots/rmse_by_time.png",
        },
    }

    write_json(
        temporary_directory / "manifest.json",
        manifest,
    )

    return context


def append_registry_entry(
    artifact_root: Path,
    entry: dict,
) -> None:
    """Append one run summary to registry.jsonl."""

    registry_file = (
        artifact_root / "registry.jsonl"
    )

    with registry_file.open(
        "a",
        encoding="utf-8",
    ) as file:
        file.write(
            json.dumps(
                entry,
                sort_keys=True,
            )
            + "\n"
        )


def complete_run(context: RunContext) -> Path:
    """Finalize a successful run and update the registry."""

    manifest_file = (
        context.temporary_directory
        / "manifest.json"
    )

    manifest = read_json(manifest_file)

    completed_at = datetime.now(
        timezone.utc
    ).isoformat()

    manifest["status"] = "completed"
    manifest["completed_at"] = completed_at

    write_json(
        manifest_file,
        manifest,
    )

    context.temporary_directory.rename(
        context.final_directory
    )

    registry_entry = {
        "run_id": context.run_id,
        "status": "completed",
        "created_at": context.created_at,
        "completed_at": completed_at,
        "initial_condition": (
            context.config.initial_condition
        ),
        "viscosity": context.config.viscosity,
        "t_final": context.config.t_final,
        "reference_n_x": context.config.n_x,
        "prediction_n_x": context.coarse_n_x,
        "path": (
            f"runs/{context.run_id}"
        ),
    }

    append_registry_entry(
        context.artifact_root,
        registry_entry,
    )

    latest_file = (
        context.artifact_root
        / "latest_run.txt"
    )

    temporary_latest_file = (
        context.artifact_root
        / ".latest_run.tmp"
    )

    temporary_latest_file.write_text(
        context.run_id + "\n",
        encoding="utf-8",
    )

    temporary_latest_file.replace(
        latest_file
    )

    return context.final_directory


def fail_run(
    context: RunContext,
    error: Exception,
) -> Path:
    """Preserve a failed run without treating it as completed."""

    manifest_file = (
        context.temporary_directory
        / "manifest.json"
    )

    manifest = read_json(manifest_file)

    failed_at = datetime.now(
        timezone.utc
    ).isoformat()

    manifest["status"] = "failed"
    manifest["failed_at"] = failed_at
    manifest["error_type"] = type(error).__name__
    manifest["error_message"] = str(error)

    write_json(
        manifest_file,
        manifest,
    )

    failed_root = (
        context.artifact_root / "failed"
    )

    failed_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    failed_directory = (
        failed_root / context.run_id
    )

    context.temporary_directory.rename(
        failed_directory
    )

    registry_entry = {
        "run_id": context.run_id,
        "status": "failed",
        "created_at": context.created_at,
        "failed_at": failed_at,
        "initial_condition": (
            context.config.initial_condition
        ),
        "viscosity": context.config.viscosity,
        "error_type": type(error).__name__,
        "path": (
            f"failed/{context.run_id}"
        ),
    }

    append_registry_entry(
        context.artifact_root,
        registry_entry,
    )

    return failed_directory


def resolve_run_directory(
    run_id: str | None = None,
    artifact_root: str | Path = DEFAULT_ARTIFACT_ROOT,
) -> Path:
    """Resolve a requested run or the latest completed run."""

    root = Path(artifact_root)

    if run_id is None:
        latest_file = root / "latest_run.txt"

        if not latest_file.exists():
            raise FileNotFoundError(
                "No latest completed run was found."
            )

        run_id = latest_file.read_text(
            encoding="utf-8"
        ).strip()

    # A run ID is a name, not an arbitrary file path.
    if (
        not run_id
        or "/" in run_id
        or "\\" in run_id
        or run_id.startswith(".")
    ):
        raise ValueError(
            "Invalid run_id."
        )

    run_directory = (
        root / "runs" / run_id
    )

    if not run_directory.exists():
        raise FileNotFoundError(
            f"Completed run not found: {run_id}"
        )

    manifest = read_json(
        run_directory / "manifest.json"
    )

    if manifest.get("status") != "completed":
        raise ValueError(
            f"Run is not completed: {run_id}"
        )

    return run_directory


def list_runs(
    artifact_root: str | Path = DEFAULT_ARTIFACT_ROOT,
) -> list[dict]:
    """Return all registry entries."""

    registry_file = (
        Path(artifact_root)
        / "registry.jsonl"
    )

    if not registry_file.exists():
        return []

    entries = []

    for line in registry_file.read_text(
        encoding="utf-8"
    ).splitlines():
        if line.strip():
            entries.append(
                json.loads(line)
            )

    return entries