"""Constraint definitions and the augmented-Lagrangian state of the constrained attack."""

from collections.abc import Callable

import torch
from attr import dataclass

RHO_SCHEDULES = (
    "gradient_loss",
    "relative_decrease",
    "relative_decrease_per_constraint",
)

# ALGENCAN's defaults for the penalty growth, the required progress and the feasibility tolerance.
PENALTY_GROWTH = 10.0
PROGRESS_FACTOR = 0.5
FEASIBILITY_TOL = 1e-4


@dataclass(frozen=True)
class ConstraintDefinition:
    """
    A constraint on the data.

    **Parameters:**
    - `name`: A unique name.
    - `penalty_fn`: The raw signed residual per row, `g(x)` for `g(x) <= 0` or `h(x)` for `h(x) = 0`,
      neither squared nor rectified.
    - `test_fn`: A per-row violation indicator of shape (batch_size,).
    - `projection_fn`: The repaired values of the features it overwrites, keyed by name: values of
      shape (batch_size,) for a continuous feature, a (batch_size, n_categories) mask of admissible
      categories for a categorical one. Identities and cross-column inequalities repair only their
      derived feature.
    - `kind`: `"ineq"` for `g(x) <= 0`, `"eq"` for `h(x) = 0`.
    - `scale_feature`, `scale_power`: The residual is divided by the raw standard deviation of this
      feature to the given power; None leaves it unnormalized.
    - `derived_feature`, `deriving_fn`: For an identity, the feature it defines and the function of a
      decoded feature dict that gives its value.
    - `operands`: The continuous features `deriving_fn` reads; it must be monotone in each.
    """

    name: str
    penalty_fn: Callable
    test_fn: Callable
    projection_fn: Callable
    kind: str = "ineq"
    scale_feature: str = None
    scale_power: int = 1
    derived_feature: str = None
    deriving_fn: Callable = None
    operands: tuple = ()

    def __attrs_post_init__(self):
        if (self.derived_feature is None) != (self.deriving_fn is None):
            raise ValueError(
                f"Constraint {self.name!r} must declare `derived_feature` and `deriving_fn` together."
            )
        if self.operands and self.deriving_fn is None:
            raise ValueError(
                f"Constraint {self.name!r} declares `operands` without a `deriving_fn` to read them."
            )

    def violation(self, variables):
        """
        **Parameters:**
        - `variables`: The encoded feature dict of a batch.

        **Returns:**
        - The signed residual per row, of shape (batch_size,).
        """
        return self.penalty_fn(variables)

    def evaluate_data(self, variables):
        """
        **Parameters:**
        - `variables`: The decoded feature dict of a batch.

        **Returns:**
        - The per-row violation indicator, of shape (batch_size,).
        """
        return self.test_fn(variables)

    def project(self, variables):
        """
        **Parameters:**
        - `variables`: The encoded feature dict of a batch.

        **Returns:**
        - The repaired values of the features the constraint overwrites, keyed by name.
        """
        return self.projection_fn(variables)


class ConstraintState:
    """
    The per-row multipliers `lambda_`, the penalty parameter `rho` and the residual normalizer `scale`
    of one constraint. `rho` is a float, or a per-row tensor under `relative_decrease_per_constraint`.

    **Parameters:**
    - `rho`: The initial penalty parameter.
    - `rho_max`: The upper bound of the penalty parameter.
    - `device`: The device of the multipliers.
    """

    def __init__(
        self,
        rho=0.2,
        rho_max=1e4,
        device=None,
    ):
        self.device = device
        self.rho0 = rho
        self.rho = rho
        self.rho_max = rho_max
        self.scale = 1.0

        self.lambda_ = torch.tensor(0.0, device=device)
        self.last_violation = 0.0
        self.window = []
        self.infeasibility = 0.0

    def reset(self):
        """Reset the multipliers, the penalty parameter and the violation history."""
        self.lambda_ = torch.tensor(0.0, device=self.device)
        self.rho = self.rho0
        self.last_violation = 0.0
        self.window = []
        self.infeasibility = 0.0

    def drain_window(self):
        """Mean violation over the inner steps since the last outer step; empties the window."""
        mean = (
            sum(self.window) / len(self.window) if self.window else self.last_violation
        )
        self.window = []
        return mean


class ConstraintManager:
    """The constraints of a dataset and their augmented-Lagrangian states."""

    def __init__(self):
        self.definitions = {}
        self.states = {}
        self._previous_infeasibility = None
        self._outer_steps = 0

    def add(
        self,
        definition,
        rho_init=0.2,
        rho_max=1e4,
        device=None,
    ):
        """
        **Parameters:**
        - `definition`: The `ConstraintDefinition` to add.
        - `rho_init`: The initial penalty parameter, restored by `reset()`.
        - `rho_max`: The upper bound of the penalty parameter.
        - `device`: The device of the multipliers.
        """
        self.definitions[definition.name] = definition

        self.states[definition.name] = ConstraintState(
            rho=rho_init,
            rho_max=rho_max,
            device=device,
        )
        return self

    def set_scales(self, scales):
        """
        **Parameters:**
        - `scales`: The residual normalizer per constraint name; constraints not named keep 1.0.
        """
        for name, scale in scales.items():
            self.states[name].scale = float(scale)
        return self

    def reset(self):
        """Reset the multipliers, penalty parameters and violation history of every constraint."""
        for state in self.states.values():
            state.reset()
        self._previous_infeasibility = None
        self._outer_steps = 0
        return self

    def augmented_loss(self, variables):
        """
        The augmented-Lagrangian penalty, summed over rows. The first call after `reset()` also records
        the infeasibility measure at the starting point.

        **Parameters:**
        - `variables`: The encoded feature dict of the current reconstruction.

        **Returns:**
        - The penalty as a scalar tensor.
        """
        if self._previous_infeasibility is None:
            self._previous_infeasibility = _overall_measure(
                self._component_measures(self._residuals(variables))
            )

        total = 0.0

        for name, definition in self.definitions.items():
            state = self.states[name]

            v = definition.violation(variables) / state.scale

            if definition.kind == "ineq":
                state.last_violation = float(torch.clamp(v, min=0.0).detach().mean())
                slack = torch.clamp(v + state.lambda_ / state.rho, min=0.0)
                term = 1 / 2 * (state.rho * slack**2 - state.lambda_**2 / state.rho)
            else:
                state.last_violation = float(v.detach().abs().mean())
                term = (1 / 2) * (
                    state.rho * (v + state.lambda_ / state.rho) ** 2
                    - state.lambda_**2 / state.rho
                )

            state.window.append(state.last_violation)
            total = total + term.sum()

        return total

    @torch.no_grad()
    def dual_step(
        self, variables, schedule="gradient_loss", reconstruction_loss=0.0, target=0.005
    ):
        """
        One outer step: update the multipliers, then grow `rho` up to `rho_max` by `schedule`:

        - `"gradient_loss"`: by `max(2 - reconstruction_loss, 1)` for every constraint whose mean
          violation since the last outer step exceeds `target`.
        - `"relative_decrease"`: the shared schedule, one `rho` for all constraints (Birgin & Martínez
          2014, Algorithm 4.1).
        - `"relative_decrease_per_constraint"`: the per-constraint schedule, one `rho` per
          (constraint, row) (Andreani et al. 2008, Algorithm A2).

        The relative schedules stop growing `rho` once the infeasibility measure is at most
        `FEASIBILITY_TOL`, where ALGENCAN would terminate.

        **Parameters:**
        - `variables`: The encoded feature dict of the current reconstruction.
        - `schedule`: One of `RHO_SCHEDULES`.
        - `reconstruction_loss`: The current gradient-matching loss, for `"gradient_loss"`.
        - `target`: The normalized violation tolerance of `"gradient_loss"`.
        """
        if schedule not in RHO_SCHEDULES:
            raise ValueError(
                f"Unknown rho schedule {schedule!r}; available are {RHO_SCHEDULES}."
            )

        residuals = self._residuals(variables)
        measures = self._component_measures(residuals)
        infeasibility = _overall_measure(measures)
        windowed_violations = {
            name: state.drain_window() for name, state in self.states.items()
        }
        self._outer_steps += 1

        self._update_multipliers(residuals)

        if schedule == "gradient_loss":
            self._grow_violated(
                windowed_violations, target, beta=max(2 - reconstruction_loss, 1.0)
            )
        elif schedule == "relative_decrease":
            self._grow_shared_on_slow_progress(infeasibility)
        else:
            self._grow_lagging_components(measures, infeasibility)

        for name, measure in measures.items():
            self.states[name].infeasibility = float(measure.max())
        self._previous_infeasibility = infeasibility

    @torch.no_grad()
    def _residuals(self, variables):
        """The normalized signed residual of every constraint, keyed by name."""
        return {
            name: definition.violation(variables) / self.states[name].scale
            for name, definition in self.definitions.items()
        }

    def _component_measures(self, residuals):
        """Per-row terms of the infeasibility measure of Birgin & Martínez (2014), eq. (4.9)."""
        measures = {}
        for name, residual in residuals.items():
            state = self.states[name]
            if self.definitions[name].kind == "ineq":
                measures[name] = torch.minimum(
                    -residual, state.lambda_ / state.rho
                ).abs()
            else:
                measures[name] = residual.abs()
        return measures

    def _update_multipliers(self, residuals):
        for name, residual in residuals.items():
            state = self.states[name]
            if self.definitions[name].kind == "ineq":
                state.lambda_ = state.rho * torch.clamp(
                    residual + state.lambda_ / state.rho, min=0
                )
            else:
                state.lambda_ = state.lambda_ + state.rho * residual

    def _grow_violated(self, windowed_violations, target, beta):
        for name, violation in windowed_violations.items():
            if violation > target:
                state = self.states[name]
                state.rho = min(state.rho * beta, state.rho_max)

    def _grow_shared_on_slow_progress(self, infeasibility):
        if self._outer_steps == 1 or not self._progress_too_slow(infeasibility):
            return
        for state in self.states.values():
            state.rho = min(state.rho * PENALTY_GROWTH, state.rho_max)

    def _grow_lagging_components(self, measures, infeasibility):
        if self._previous_infeasibility is None or infeasibility <= FEASIBILITY_TOL:
            return
        threshold = PROGRESS_FACTOR * self._previous_infeasibility
        for name, measure in measures.items():
            state = self.states[name]
            rho = (
                state.rho
                if torch.is_tensor(state.rho)
                else torch.full_like(measure, state.rho)
            )
            grown = torch.clamp(rho * PENALTY_GROWTH, max=state.rho_max)
            state.rho = torch.where(measure > threshold, grown, rho)

    def _progress_too_slow(self, infeasibility):
        return infeasibility > max(
            FEASIBILITY_TOL, PROGRESS_FACTOR * self._previous_infeasibility
        )

    def summary(self):
        """
        **Returns:**
        - Per constraint name: `rho` (the mean over rows if per-row) and `rho_row_max`, `lambda_mean`,
          `lambda_max` and `lambda_abs_mean`, the last `violation`, and its `infeasibility` at the last
          outer step.
        """
        result = {}

        for name in self.definitions:
            state = self.states[name]
            lambda_ = state.lambda_.float()
            rho_mean, rho_row_max = _rho_statistics(state.rho)

            result[name] = {
                "rho": rho_mean,
                "rho_row_max": rho_row_max,
                "lambda_mean": float(lambda_.mean()),
                "lambda_max": float(lambda_.max()),
                "lambda_abs_mean": float(lambda_.abs().mean()),
                "violation": state.last_violation,
                "infeasibility": state.infeasibility,
            }

        return result


def _overall_measure(measures):
    """The infeasibility measure: the largest per-row term over all constraints."""
    return max((float(measure.max()) for measure in measures.values()), default=0.0)


def _rho_statistics(rho):
    """The mean and the largest row value of a float or per-row `rho`."""
    if torch.is_tensor(rho):
        return float(rho.mean()), float(rho.max())
    return rho, rho
