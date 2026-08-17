from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from src.schemas import SimulationConfig


def build_initial_condition(
    x: np.ndarray,
    config: SimulationConfig,
) -> np.ndarray:
    """Create the requested initial velocity field."""

    domain_length = config.x_max - config.x_min

    if config.initial_condition == "sine":
        normalized_x = (
            (x - config.x_min) / domain_length
        )

        return config.amplitude * np.sin(
            2.0 * np.pi * config.cycles * normalized_x
        )

    if config.initial_condition == "gaussian":
        return config.amplitude * np.exp(
            -0.5 * ((x - config.center) / config.width) ** 2
        )

    if config.initial_condition == "step":
        return np.where(
            x < config.center,
            config.amplitude,
            -config.amplitude,
        )

    # Pydantic should prevent this from happening.
    raise ValueError(
        f"Unsupported initial condition: "
        f"{config.initial_condition}"
    )


def solve_burgers(
    viscosity: float | None = None,
    n_x: int | None = None,
    t_final: float | None = None,
    n_snapshots: int | None = None,
    config: SimulationConfig | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve the 1D viscous Burgers equation.

    A SimulationConfig can specify the complete experiment.
    The individual arguments remain available so older code and
    tests continue to work.
    """

    base_config = config or SimulationConfig()

    # Individual arguments override values from the configuration.
    updates = {}

    if viscosity is not None:
        updates["viscosity"] = viscosity

    if n_x is not None:
        updates["n_x"] = n_x

    if t_final is not None:
        updates["t_final"] = t_final

    if n_snapshots is not None:
        updates["n_snapshots"] = n_snapshots

    configuration_data = base_config.model_dump()
    configuration_data.update(updates)

    # Revalidate after applying any overrides.
    active_config = SimulationConfig(**configuration_data)

    x = np.linspace(
        active_config.x_min,
        active_config.x_max,
        active_config.n_x,
        endpoint=False,
    )

    dx = x[1] - x[0]

    u = build_initial_condition(x, active_config)

    times = np.linspace(
        0.0,
        active_config.t_final,
        active_config.n_snapshots,
    )

    solutions = np.empty(
        (active_config.n_snapshots, active_config.n_x)
    )
    solutions[0] = u.copy()

    current_time = 0.0

    for snapshot_index, target_time in enumerate(
        times[1:],
        start=1,
    ):
        while current_time < target_time:
            max_speed = max(
                float(np.max(np.abs(u))),
                1e-8,
            )

            advection_dt = 0.35 * dx / max_speed
            diffusion_dt = (
                0.40 * dx**2 / active_config.viscosity
            )

            dt = min(
                advection_dt,
                diffusion_dt,
                target_time - current_time,
            )

            # Rusanov flux for nonlinear advection.
            u_right = np.roll(u, -1)

            wave_speed = np.maximum(
                np.abs(u),
                np.abs(u_right),
            )

            flux_right = (
                0.25 * (u**2 + u_right**2)
                - 0.5
                * wave_speed
                * (u_right - u)
            )

            flux_left = np.roll(flux_right, 1)

            flux_divergence = (
                flux_right - flux_left
            ) / dx

            # Central finite difference for diffusion.
            u_xx = (
                u_right
                - 2.0 * u
                + np.roll(u, 1)
            ) / dx**2

            u = u + dt * (
                -flux_divergence
                + active_config.viscosity * u_xx
            )

            current_time += dt

        solutions[snapshot_index] = u.copy()

    return x, times, solutions


def save_results(
    x: np.ndarray,
    times: np.ndarray,
    solutions: np.ndarray,
    config: SimulationConfig | None = None,
    output_directory: str = "artifacts",
) -> None:
    """Save numerical data, configuration, and visualization."""

    active_config = config or SimulationConfig()

    output_path = Path(output_directory)
    output_path.mkdir(parents=True, exist_ok=True)

    np.savez(
        output_path / "burgers_reference.npz",
        x=x,
        times=times,
        solutions=solutions,
        configuration=active_config.model_dump_json(),
    )

    plt.figure(figsize=(8, 5))

    for index in [
        0,
        len(times) // 2,
        len(times) - 1,
    ]:
        plt.plot(
            x,
            solutions[index],
            label=f"t = {times[index]:.2f}",
        )

    plt.xlabel("x")
    plt.ylabel("u(x, t)")
    plt.title(
        "Reference solution: "
        f"{active_config.initial_condition} initial condition"
    )
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        output_path / "burgers_reference.png",
        dpi=200,
    )
    plt.close()


if __name__ == "__main__":
    simulation_config = SimulationConfig()

    x_values, time_values, solution_values = solve_burgers(
        config=simulation_config
    )

    save_results(
        x_values,
        time_values,
        solution_values,
        config=simulation_config,
    )

    print(
        "Reference data saved to "
        "artifacts/burgers_reference.npz"
    )
    print(
        "Plot saved to "
        "artifacts/burgers_reference.png"
    )
    print(
        f"Solution array shape: "
        f"{solution_values.shape}"
    )
    print(
        f"Configuration: {simulation_config}"
    )