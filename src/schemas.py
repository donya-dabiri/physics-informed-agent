from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator


class SimulationConfig(BaseModel):
    """Validated inputs for one Burgers-equation simulation."""

    # Reject parameters that are misspelled or unsupported.
    model_config = ConfigDict(extra="forbid")

    # Spatial domain
    x_min: float = -1.0
    x_max: float = 1.0
    n_x: int = Field(default=256, ge=32, le=4096)

    # Time domain
    t_final: float = Field(default=1.0, gt=0.0)
    n_snapshots: int = Field(default=11, ge=3, le=501)

    # Physical parameter
    viscosity: float = Field(
        default=0.01 / np.pi,
        gt=0.0,
    )

    # Initial-condition selection
    initial_condition: Literal[
        "sine",
        "gaussian",
        "step",
    ] = "sine"

    # Initial-condition parameters
    amplitude: float = 1.0
    cycles: int = Field(default=1, ge=1, le=20)
    center: float = 0.0
    width: float = Field(default=0.2, gt=0.0)

    @model_validator(mode="after")
    def validate_configuration(self) -> "SimulationConfig":
        """Check relationships between multiple parameters."""

        if self.x_max <= self.x_min:
            raise ValueError("x_max must be greater than x_min.")

        if self.initial_condition in {"gaussian", "step"}:
            if not self.x_min <= self.center <= self.x_max:
                raise ValueError(
                    "center must lie between x_min and x_max."
                )

        domain_length = self.x_max - self.x_min

        if self.width >= domain_length:
            raise ValueError(
                "width must be smaller than the spatial domain."
            )

        return self