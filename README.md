# Physics-Informed Agent

An LLM agent that runs and diagnoses numerical experiments for the 1D viscous
Burgers' equation — a nonlinear PDE (shocks + diffusion + advection) commonly
used as a benchmark in scientific machine learning.

The agent doesn't just run one simulation and print a number. It maintains a
persistent, non-destructive **experiment registry**, exposes physics-aware
**diagnostic tools** (prediction error *and* PDE residual, not just error vs.
reference), and can be given a goal plus a run budget (e.g. *"find the coarse
grid size that best balances accuracy and cost, using at most 3 runs"*) and
left to run → diagnose → compare → recommend on its own.

## How it works

1. **Solver** ([src/burgers_solver.py](src/burgers_solver.py)) — a
   finite-volume/finite-difference solver (Rusanov flux for advection, central
   differences for diffusion, adaptive CFL timestepping) that produces a
   high-resolution reference solution for a chosen initial condition
   (`sine`, `gaussian`, or `step`), viscosity, and domain.
2. **Coarse "prediction"** ([src/create_prediction.py](src/create_prediction.py))
   — the same solver re-run on a much coarser grid and interpolated back onto
   the fine grid, standing in for what a trained ML surrogate model would
   produce.
3. **Experiment registry** ([src/experiment_store.py](src/experiment_store.py))
   — every run gets a unique `run_id` and its own directory under
   `artifacts/runs/`. Nothing is overwritten; failed runs are quarantined
   separately; `registry.jsonl` and `latest_run.txt` make every past
   experiment discoverable later.
4. **Diagnostics** ([src/diagnostics.py](src/diagnostics.py)) — prediction
   error (RMSE, MAE, max error, worst time step) *and* the PDE physics
   residual `r = u_t + u·u_x − ν·u_xx`, computed independently of whether the
   prediction matches the reference.
5. **The agent** ([src/agent.py](src/agent.py)) — wraps all of the above as
   tools for an LLM (via the [OpenAI Agents SDK](https://github.com/openai/openai-agents-python)),
   with rules that keep it from inventing numbers and a goal-directed mode
   for autonomous run/diagnose/compare loops under a fixed budget.

See [agent_tools_diagram.html](agent_tools_diagram.html) for a visual
overview of the agent's tools.

## Setup

Requires Python 3.11+.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Copy the env template and add your API key:

```bash
cp .env.example .env
# then edit .env and set OPENAI_API_KEY
```

## Usage

Start the interactive agent:

```bash
python -m src.agent
```

Example prompts:

```
Run a sine experiment and analyze it.
List every experiment that's been run so far.
Find the coarse grid size that best balances accuracy and cost, using at most 3 new experiments.
Compare runs <run_id_1>, <run_id_2>, and <run_id_3> by global RMSE.
```

You can also run the solver directly, without the agent:

```bash
python -m src.burgers_solver       # writes artifacts/burgers_reference.png
python -m src.create_prediction    # writes artifacts/reference_vs_prediction.png
python -m src.diagnostics          # prints a full diagnostics report for the latest run
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

## Project structure

```
src/
  agent.py             agent + tool definitions
  burgers_solver.py     PDE solver + initial conditions
  create_prediction.py  coarse-grid stand-in "model" prediction
  experiment.py         orchestrates one full run (solve + predict + register)
  experiment_store.py   run registry: IDs, directories, manifest, registry.jsonl
  diagnostics.py         error metrics, physics residual, plots
  schemas.py             SimulationConfig (validated experiment parameters)
tests/
  test_burgers_solver.py
artifacts/               generated at runtime — one directory per run (gitignored)
```
