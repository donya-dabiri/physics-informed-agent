import numpy as np

from src.burgers_solver import solve_burgers


def test_solution_shape_and_finiteness() -> None:
    x, times, solutions = solve_burgers(
        n_x=64,
        t_final=0.2,
        n_snapshots=5,
    )

    assert x.shape == (64,)
    assert times.shape == (5,)
    assert solutions.shape == (5, 64)
    assert np.all(np.isfinite(solutions))


def test_periodic_mass_conservation() -> None:
    _, _, solutions = solve_burgers(
        n_x=128,
        t_final=0.5,
        n_snapshots=6,
    )

    spatial_means = np.mean(solutions, axis=1)

    assert np.allclose(
        spatial_means,
        spatial_means[0],
        atol=1e-10,
    )


def test_kinetic_energy_does_not_increase() -> None:
    _, _, solutions = solve_burgers(
        n_x=128,
        t_final=0.5,
        n_snapshots=6,
    )

    kinetic_energy = 0.5 * np.mean(solutions**2, axis=1)

    assert np.all(np.diff(kinetic_energy) <= 1e-10)


def test_invalid_viscosity_is_rejected() -> None:
    try:
        solve_burgers(viscosity=0.0)
    except ValueError as error:
        assert "viscosity" in str(error)
    else:
        raise AssertionError("Expected a ValueError for zero viscosity.")