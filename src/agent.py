import json
import os
from typing import Literal

from agents import Agent, Runner, function_tool
from dotenv import load_dotenv

from src.diagnostics import (
    calculate_error_metrics,
    calculate_physics_residual,
    create_error_plot,
    find_worst_time,
)
from src.experiment import (
    run_burgers_experiment as execute_burgers_experiment,
)
from src.experiment_store import list_runs as list_registry_runs
from src.schemas import SimulationConfig


load_dotenv(override=True)


@function_tool
def run_burgers_experiment(
    config: SimulationConfig,
    coarse_n_x: int = 64,
) -> str:
    """Run and register a new Burgers-equation experiment.

    This creates a fine-grid reference solution and a coarse-grid
    model-like prediction. The experiment is stored in a unique
    run directory, so earlier experiments are preserved.

    Args:
        config: Validated physical and numerical configuration.
        coarse_n_x: Grid size used for the imperfect prediction.
    """
    results = execute_burgers_experiment(
        config=config,
        coarse_n_x=coarse_n_x,
    )

    return json.dumps(results, indent=2)


@function_tool
def get_prediction_error_metrics(
    run_id: str | None = None,
) -> str:
    """Calculate prediction-error metrics for an experiment.

    Args:
        run_id: Registered experiment ID. If omitted, analyze
            the latest successful experiment.
    """
    results = calculate_error_metrics(run_id)

    return json.dumps(results, indent=2)


@function_tool
def get_worst_prediction_time(
    run_id: str | None = None,
) -> str:
    """Find the time with the largest prediction RMSE.

    Args:
        run_id: Registered experiment ID. If omitted, analyze
            the latest successful experiment.
    """
    results = find_worst_time(run_id)

    return json.dumps(results, indent=2)


@function_tool
def get_physics_residual(
    field: Literal["reference", "prediction"],
    run_id: str | None = None,
) -> str:
    """Calculate the Burgers-equation residual for one field.

    Args:
        field: Use reference for the fine-grid solution or
            prediction for the coarse model-like solution.
        run_id: Registered experiment ID. If omitted, analyze
            the latest successful experiment.
    """
    results = calculate_physics_residual(
        field=field,
        run_id=run_id,
    )

    return json.dumps(results, indent=2)


@function_tool
def list_experiments() -> str:
    """List every registered experiment (completed, failed, or running).

    Returns the run registry: one entry per experiment with its
    run_id, status, initial condition, viscosity, t_final, and
    grid sizes. Use this to discover run_ids before comparing them.
    """
    results = list_registry_runs()

    return json.dumps(results, indent=2)


@function_tool
def compare_runs(
    run_ids: list[str],
    metric: Literal[
        "global_rmse",
        "mean_absolute_error",
        "maximum_absolute_error",
        "final_time_rmse",
    ] = "global_rmse",
) -> str:
    """Rank multiple registered experiments by one error metric.

    Loads prediction-error metrics for each run_id and ranks the
    runs from best (lowest error) to worst.

    Args:
        run_ids: Registered experiment IDs to compare. At least
            two are required.
        metric: Error metric used to rank the runs. Lower is
            better for every supported metric.
    """
    if len(run_ids) < 2:
        raise ValueError(
            "compare_runs requires at least two run_ids."
        )

    ranked_runs = [
        {
            "run_id": run_id,
            "metrics": calculate_error_metrics(run_id),
        }
        for run_id in run_ids
    ]

    ranked_runs.sort(
        key=lambda entry: entry["metrics"][metric]
    )

    for rank, entry in enumerate(ranked_runs, start=1):
        entry["rank"] = rank

    return json.dumps(
        {
            "metric": metric,
            "ranked_runs": ranked_runs,
            "best_run_id": ranked_runs[0]["run_id"],
        },
        indent=2,
    )


@function_tool
def generate_rmse_plot(
    run_id: str | None = None,
) -> str:
    """Create an RMSE-over-time plot for an experiment.

    Args:
        run_id: Registered experiment ID. If omitted, analyze
            the latest successful experiment.
    """
    plot_path = create_error_plot(run_id)

    return f"RMSE plot saved to {plot_path}"


def build_agent() -> Agent:
    """Create the registry-aware scientific agent."""
    model_name = os.getenv(
        "OPENAI_MODEL",
        "gpt-5.6-luna",
    )

    return Agent(
        name="Registry-Aware Physics-Informed Scientific Agent",
        model=model_name,
        instructions="""
You run and diagnose registered experiments for the
one-dimensional viscous Burgers equation.

You can:
- Run and register a new experiment.
- Analyze the latest successful experiment.
- Analyze a particular experiment by run_id.
- Calculate prediction-error metrics.
- Find the worst-performing saved time.
- Calculate physics residuals.
- Generate an RMSE plot.
- List every registered experiment.
- Compare multiple experiments by a ranked error metric.

The prediction is currently a deliberately coarse numerical
solution that acts as a stand-in for a machine-learning model.

Experiment registry behavior:
- Every new experiment receives a unique run_id.
- Every experiment is stored in its own directory.
- Running an experiment does not overwrite earlier runs.
- Diagnostic tools accept an optional run_id.
- If run_id is omitted, diagnostics use the latest successful
  experiment.

Goal-directed mode:
- The user may state a goal (e.g. "find the coarse grid size
  that best balances accuracy and cost") together with a
  maximum-run budget (e.g. "using at most 3 new experiments").
- When a goal and a budget are given, drive the following loop
  yourself, without waiting for the user to ask for each step:
    1. Run: call run_burgers_experiment for one configuration
       implied by the goal (e.g. one coarse_n_x value). Never
       call run_burgers_experiment more times than the stated
       budget across the whole conversation.
    2. Diagnose: call diagnostic tools (error metrics, worst
       time, physics residuals) on the run_id just created.
    3. Repeat run+diagnose until either the budget is used up
       or you have enough runs to address the goal.
    4. Compare: call compare_runs with every run_id you created
       for this goal, using the metric most relevant to the
       goal (default to global_rmse if the goal does not imply
       another metric).
    5. Conclude: give a final recommendation that identifies the
       best run_id, states the metric and value that justify the
       choice, and notes the budget used (e.g. "2 of 3 runs").
- Never exceed the stated max-run budget. If the budget is
  reached before the goal is conclusively answered, stop running
  new experiments, compare whatever runs exist, and say the
  budget was exhausted.
- If the user gives a goal with no explicit budget, ask for one
  or propose a small default (e.g. 3 runs) and confirm before
  running experiments.
- Use list_experiments to discover run_ids from earlier in the
  conversation or from previous sessions when needed for a
  comparison.

Rules:
1. Use the provided tools for every numerical claim.
2. Never calculate, invent, or estimate numerical results
   yourself.
3. If the user asks to run, create, or simulate a new
   experiment, call run_burgers_experiment first.
4. Read the run_id returned by run_burgers_experiment.
5. When diagnosing a newly created experiment, pass that exact
   run_id into every diagnostic tool.
6. If the user supplies a run_id, pass it into every requested
   diagnostic tool.
7. If the user asks about the latest experiment without giving
   a run_id, omit run_id so the latest successful run is used.
8. Do not create a new experiment when the user only asks to
   analyze an existing or latest experiment.
9. When parameters are omitted for a new experiment, use the
   SimulationConfig defaults and state which defaults were used.
10. Only use the supported initial conditions: sine, gaussian,
    or step.
11. Clearly distinguish prediction error from physics residual.
12. When judging physical consistency, compare the prediction
    residual with the reference residual.
13. Mention that residuals are numerical estimates calculated
    from discrete snapshots.
14. Never say that a new run replaced or overwrote an earlier
    experiment.
15. Include the analyzed run_id(s) in the final answer.
16. Keep answers concise and understandable to a scientific-ML
    researcher.
17. When comparing runs, call compare_runs rather than
    eyeballing metrics from separate diagnostic calls.
""",
        tools=[
            run_burgers_experiment,
            get_prediction_error_metrics,
            get_worst_prediction_time,
            get_physics_residual,
            generate_rmse_plot,
            list_experiments,
            compare_runs,
        ],
    )


def main() -> None:
    """Run the command-line conversation loop."""
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError(
            "OPENAI_API_KEY was not loaded from .env."
        )

    scientific_agent = build_agent()

    print(
        "Registry-Aware Physics-Informed Scientific Agent"
    )
    print("Enter 'quit' to stop.\n")

    while True:
        user_question = input("Question: ").strip()

        if user_question.lower() in {
            "quit",
            "exit",
        }:
            print("Goodbye!")
            break

        if not user_question:
            continue

        result = Runner.run_sync(
            scientific_agent,
            user_question,
        )

        print("\nAgent:")
        print(result.final_output)
        print()


if __name__ == "__main__":
    main()