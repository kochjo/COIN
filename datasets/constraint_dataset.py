"""A dataset whose feasible region is described by registered constraints."""

import itertools
from abc import abstractmethod
from numbers import Real

import numpy as np
import torch
from torch.nn.functional import one_hot

from .base_dataset import BaseDataset
from .constraint import ConstraintManager
from .utils import _to_numpy

CATEGORICAL_PROJECTIONS = ("softmax", "ste")
CATEGORICAL_WRITES = ("margin", "hard")

# TabLeak's match tolerance in standard deviations, `create_tolerance_map`'s default.
TABLEAK_TOLERANCE = 0.319

# Keeps a decoded integer's rounding range half-open, [x - 1/2, x + 1/2).
ROUNDING_HALF_WIDTH = float(np.nextafter(0.5, 0.0))


class ConstraintDataset(BaseDataset):
    """
    `penalty_fn` and `projection_fn` read the encoded batch (`_encoded_feature_dict`), `test_fn` the
    decoded one (`_decoded_feature_dict`). A subclass calls `_register_constraints` with its definitions
    and `_apply_constraint_scales` once the standardization statistics and index maps exist.
    """

    @abstractmethod
    def __init__(
        self,
        name,
        device,
        random_state=42,
        categorical_projection="ste",
    ):
        super().__init__(name=name, device=device, random_state=random_state)

        if categorical_projection not in CATEGORICAL_PROJECTIONS:
            raise ValueError(
                f"Unknown categorical_projection {categorical_projection!r}; "
                f"available are {CATEGORICAL_PROJECTIONS}."
            )
        self.categorical_projection = categorical_projection
        self._constraints = ConstraintManager()
        self.equality_tolerance = "decoding"

    @property
    def equality_tolerance(self):
        """
        The tolerance for identities, used only where `constraint_violation_masks` is called with
        `apply_equality_tolerance=True`. A row violates an identity only if its `test_fn` flags it and
        the tolerance does not accept it:

        - `"decoding"`: accept a row that decodes from some real-valued row satisfying the identity
          exactly, i.e. with every rounded operand anywhere in its rounding range.
        - `None`: the `test_fn` alone.
        - a number `epsilon >= 0`: accept a row whose derived feature lies within `epsilon` standard
          deviations of its deriving function.
        """
        return self._equality_tolerance

    @equality_tolerance.setter
    def equality_tolerance(self, tolerance):
        valid_number = (
            isinstance(tolerance, Real)
            and not isinstance(tolerance, bool)
            and tolerance >= 0
        )
        if tolerance is not None and tolerance != "decoding" and not valid_number:
            raise ValueError(
                f"Unknown equality tolerance {tolerance!r}; use None, 'decoding' or a number >= 0."
            )
        self._equality_tolerance = tolerance

    def _register_constraints(self, definitions, rho_max=1e4, rho_init=0.2):
        """
        :param definitions: (iterable of ConstraintDefinition) The constraints to register.
        :param rho_max: (float) The upper bound of each penalty parameter.
        :param rho_init: (float) The initial penalty parameter, restored on reset.
        """
        if rho_max <= 0:
            raise ValueError(f"rho_max must be positive, got {rho_max}")
        if rho_init <= 0:
            raise ValueError(f"rho_init must be positive, got {rho_init}")
        elif rho_init > rho_max:
            raise ValueError(f"rho_init={rho_init} exceeds rho_max={rho_max}")
        elif rho_init == rho_max:
            print(
                f"Warning: rho_init={rho_init} equals rho_max={rho_max}, so the penalty parameter will never increase."
            )

        for definition in definitions:
            self._constraints.add(definition, rho_max=rho_max, rho_init=rho_init)

    def _continuous_feature_stds(self):
        """The raw standard deviation of each continuous feature, keyed by name."""
        return {
            name: float(self.std[indices[0]])
            for name, (feature_type, indices) in self.train_feature_index_map.items()
            if feature_type == "cont"
        }

    def _apply_constraint_scales(self):
        """Normalize each constraint's residual by its declared scale; needs the statistics and index maps."""
        stds = self._continuous_feature_stds()
        self._constraints.set_scales(
            {
                name: stds[definition.scale_feature] ** definition.scale_power
                for name, definition in self._constraints.definitions.items()
                if definition.scale_feature is not None
            }
        )

    def _project_categorical(self, block):
        """
        A raw categorical block as indicators: its softmax, or under `ste` the hard one-hot with the
        softmax's gradient.
        """
        probabilities = torch.softmax(block, dim=-1)
        if self.categorical_projection == "softmax":
            return probabilities
        hard = one_hot(block.argmax(dim=-1), block.shape[-1]).to(probabilities.dtype)
        return (
            hard + probabilities - probabilities.detach()
        )

    def _encoded_feature_dict(self, variables, project=True):
        """
        Features of a de-standardized batch as `penalty_fn` reads them.

        :param variables: (torch.tensor) The de-standardized batch of shape (batch_size, num_features).
        :param project: (bool) Whether to pass the categorical blocks through `_project_categorical`;
            False for exact one-hot blocks.
        """
        features = {}
        for name, (feature_type, indices) in self.train_feature_index_map.items():
            if feature_type == "cont":
                features[name] = variables[:, indices[0]]
            else:
                block = variables[:, indices]
                features[name] = self._project_categorical(block) if project else block
        return features

    def _decoded_feature_dict(self, data):
        """
        Features of a decoded batch as `test_fn` reads them, with the continuous ones cast back from the
        string array `decode_batch` returns.
        """
        data = _to_numpy(data)
        features = {}
        for i, (name, (feature_type, _)) in enumerate(
            self.train_feature_index_map.items()
        ):
            column = data[:, i]
            features[name] = (
                column.astype(np.float64) if feature_type == "cont" else column
            )
        return features

    def _as_encoded_tensor(self, data):
        """The encoded tensor of a decoded or already encoded batch."""
        if torch.is_tensor(data):
            return data
        return self.encode_batch(np.asarray(data), standardize=False)

    def reset_constraints(self):
        """Reset the multipliers and penalty parameters before a new attack."""
        self._constraints.reset()

    def calculate_augmented_loss(self, variables):
        """The augmented-Lagrangian penalty of a de-standardized reconstruction tensor."""
        return self._constraints.augmented_loss(self._encoded_feature_dict(variables))

    def update_dual_variables(
        self, variables, schedule="gradient_loss", reconstruction_loss=0.0
    ):
        """
        One outer augmented-Lagrangian step on a de-standardized reconstruction tensor.

        :param schedule: (str) One of `RHO_SCHEDULES`; see `ConstraintManager.dual_step`.
        :param reconstruction_loss: (float) The current gradient-matching loss, for `"gradient_loss"`.
        """
        self._constraints.dual_step(
            self._encoded_feature_dict(variables),
            schedule=schedule,
            reconstruction_loss=reconstruction_loss,
        )

    def project_to_feasible_set(
        self,
        variables,
        categorical_write="margin",
        tolerance=5e-3,
        max_sweeps=3,
        margin=1e-3,
    ):
        """
        Repair a batch by sweeps of every `projection_fn` until every normalized residual is within
        `tolerance`.

        :param variables: (torch.tensor) The batch in the optimization variable's space.
        :param categorical_write: (str) `"margin"` raises the chosen category just past the row's
            maximum, `"hard"` writes the one-hot.
        :param tolerance: (float) The normalized residual below which a row satisfies a constraint.
        :param max_sweeps: (int) The upper bound on the number of sweeps.
        :param margin: (float) By how much a repaired category exceeds the row's previous maximum.
        :return: (torch.tensor, dict) The repaired batch in the space of `variables`, and a report of
            the `sweeps`, the `displacement` and the fraction of rows still violating each constraint
            (`remaining_violations`).
        """
        if categorical_write not in CATEGORICAL_WRITES:
            raise ValueError(
                f"Unknown categorical_write {categorical_write!r}; "
                f"available are {CATEGORICAL_WRITES}."
            )

        with torch.no_grad():
            repaired = self._de_standardized(variables.detach()).clone()
            remaining_violations = self._violated_constraints(repaired, tolerance)
            sweeps = 0
            while remaining_violations and sweeps < max_sweeps:
                self._projection_sweep(repaired, categorical_write, margin)
                remaining_violations = self._violated_constraints(repaired, tolerance)
                sweeps += 1

            projected = self.standardize(repaired) if self.standardized else repaired
            report = {
                "sweeps": sweeps,
                "displacement": float(torch.linalg.norm(projected - variables)),
                "remaining_violations": remaining_violations,
            }
        return projected, report

    def decode_feasible(self, variables, max_sweeps=3):
        """
        The final projection: decode a reconstruction so that it satisfies every `test_fn` exactly. The
        features `decode_batch` rounds are snapped to its grid first, the sweeps run to their fixed point,
        and the repaired batch is decoded without re-standardizing it.

        :param variables: (torch.tensor) The reconstruction, standardized iff the dataset is.
        :param max_sweeps: (int) The upper bound on the number of sweeps, including the one confirming
            the fixed point.
        :return: (np.ndarray, dict) The decoded batch, and a report of the `sweeps`, whether they
            `converged`, and the `displacement` between the decodings before and after the projection.
        """
        with torch.no_grad():
            snapped = self._snapped_to_decoder_grid(
                self._de_standardized(variables.detach())
            )
            repaired = snapped.clone()
            converged = False
            sweeps = 0
            while not converged and sweeps < max_sweeps:
                previous = repaired.clone()
                self._projection_sweep(repaired, "hard", margin=None)
                converged = torch.equal(repaired, previous)
                sweeps += 1

            decoded = self.decode_batch(repaired, standardized=False)
            report = {
                "sweeps": sweeps,
                "converged": converged,
                "displacement": self._encoded_distance(
                    decoded, self.decode_batch(snapped, standardized=False)
                ),
            }
        return decoded, report

    def _snapped_to_decoder_grid(self, variables):
        """A de-standardized batch with the features `decode_batch` rounds already rounded."""
        snapped = variables.clone()
        indices = [
            self.train_feature_index_map[name][1][0] for name in self.rounded_features()
        ]
        snapped[:, indices] = torch.floor(snapped[:, indices] + 0.5)
        return snapped

    def _encoded_distance(self, decoded, other):
        """The distance between two decoded batches in the variable space."""
        return float(
            torch.linalg.norm(
                self.encode_batch(decoded, standardize=self.standardized)
                - self.encode_batch(other, standardize=self.standardized)
            )
        )

    def _de_standardized(self, variables):
        return self.de_standardize(variables) if self.standardized else variables

    def _projection_sweep(self, variables, categorical_write, margin):
        """Apply every projection once, in registration order, in place."""
        for definition in self._constraints.definitions.values():
            repairs = definition.project(self._encoded_feature_dict(variables))
            for name, repair in repairs.items():
                feature_type, indices = self.train_feature_index_map[name]
                if feature_type == "cont":
                    variables[:, indices[0]] = repair
                else:
                    variables[:, indices] = _write_categorical(
                        variables[:, indices],
                        repair,
                        categorical_write,
                        margin,
                        scale=self.std[indices] if self.standardized else 1.0,
                    )

    def _violated_constraints(self, variables, tolerance):
        """Fraction of rows outside `tolerance` per violated constraint; a non-finite residual violates."""
        features = self._encoded_feature_dict(variables)
        violated = {}
        for name, definition in self._constraints.definitions.items():
            residual = (
                definition.violation(features) / self._constraints.states[name].scale
            )
            magnitude = (
                residual.clamp(min=0) if definition.kind == "ineq" else residual.abs()
            )
            fraction = float((~(magnitude <= tolerance)).float().mean())
            if fraction > 0:
                violated[name] = fraction
        return violated

    @property
    def n_constraints(self):
        return len(self._constraints.definitions)

    def constraint_definitions(self):
        return self._constraints.definitions

    def constraint_kinds(self):
        """The kind, `"eq"` or `"ineq"`, of every constraint, keyed by name."""
        return {
            name: definition.kind
            for name, definition in self._constraints.definitions.items()
        }

    def constraint_scales(self):
        """The residual normalizer of every constraint, keyed by name."""
        return {name: state.scale for name, state in self._constraints.states.items()}

    def constraint_summary(self):
        """See `ConstraintManager.summary`."""
        return self._constraints.summary()

    def constraint_violation_masks(self, data, *, apply_equality_tolerance=False):
        """
        Per constraint, the rows of a decoded batch that violate it. `apply_equality_tolerance` relaxes
        the identities by `equality_tolerance`.

        :return: (dict) Constraint name -> boolean array of shape (batch_size,).
        """
        with torch.no_grad():
            features = self._decoded_feature_dict(data)
            masks = {
                name: np.asarray(definition.evaluate_data(features), dtype=bool)
                for name, definition in self._constraints.definitions.items()
            }
            if apply_equality_tolerance:
                for name, accepted in self._tolerated_identities(features).items():
                    masks[name] &= ~accepted
            return masks

    def test_constraint_violations(self, data, *, apply_equality_tolerance=False):
        """The fraction of rows of a decoded batch violating each constraint, keyed by name."""
        return {
            name: float(mask.mean())
            for name, mask in self.constraint_violation_masks(
                data, apply_equality_tolerance=apply_equality_tolerance
            ).items()
        }

    def identities(self):
        """The constraints that define a derived feature, keyed by name."""
        return {
            name: definition
            for name, definition in self._constraints.definitions.items()
            if definition.derived_feature is not None
        }

    def rounded_features(self):
        """The continuous features `decode_batch` rounds: all of them, as in TabLeak."""
        return {
            name
            for name, (feature_type, _) in self.train_feature_index_map.items()
            if feature_type == "cont"
        }

    def equality_gaps(self, data):
        """Per identity, the distance of the derived feature from its deriving function, in standard deviations."""
        return self._equality_gaps(self._decoded_feature_dict(data))

    def decoding_consistency(self, data):
        """Per identity, the rows the `"decoding"` tolerance accepts."""
        return self._decoding_consistency(self._decoded_feature_dict(data))

    def decoding_ranges(self, data):
        """
        Per identity, the `(low, high)` rounding range of the derived feature and the range of its
        deriving function; the `"decoding"` tolerance accepts the rows where they overlap.
        """
        return self._decoding_ranges(self._decoded_feature_dict(data))

    def _tolerated_identities(self, features):
        if self._equality_tolerance is None:
            return {}
        if self._equality_tolerance == "decoding":
            return self._decoding_consistency(features)
        return {
            name: gap <= self._equality_tolerance
            for name, gap in self._equality_gaps(features).items()
        }

    def _equality_gaps(self, features):
        stds = self._continuous_feature_stds()
        with np.errstate(invalid="ignore"):
            return {
                name: np.abs(
                    features[definition.derived_feature]
                    - _deriving_value(definition, features)
                )
                / stds[definition.derived_feature]
                for name, definition in self.identities().items()
            }

    def _decoding_consistency(self, features):
        with np.errstate(invalid="ignore"):
            return {
                name: (low <= deriving_high) & (high >= deriving_low)
                for name, ((low, high), (deriving_low, deriving_high)) in (
                    self._decoding_ranges(features).items()
                )
            }

    def _decoding_ranges(self, features):
        """The deriving function's range spans the corners of the operands' rounding ranges."""
        rounded = self.rounded_features()
        ranges = {}
        with np.errstate(invalid="ignore"):
            for name, definition in self.identities().items():
                corners = itertools.product(
                    *[
                        self._rounding_range(operand, features, rounded)
                        for operand in definition.operands
                    ]
                )
                deriving = np.stack(
                    [
                        _deriving_value(
                            definition,
                            {**features, **dict(zip(definition.operands, corner))},
                        )
                        for corner in corners
                    ]
                )
                ranges[name] = (
                    self._rounding_range(definition.derived_feature, features, rounded),
                    (deriving.min(axis=0), deriving.max(axis=0)),
                )
        return ranges

    def _rounding_range(self, feature, features, rounded):
        """The values a decoded feature could have been rounded from, within its bounds."""
        value = features[feature]
        if feature not in rounded:
            return value, value
        lower, upper = self.continuous_bounds[feature]
        return (
            np.maximum(value - ROUNDING_HALF_WIDTH, lower),
            np.minimum(value + ROUNDING_HALF_WIDTH, upper),
        )

    def constraint_residuals(self, data):
        """The unnormalized signed residual per row of every constraint, on a decoded or encoded batch."""
        with torch.no_grad():
            features = self._encoded_feature_dict(
                self._as_encoded_tensor(data), project=False
            )
            return {
                name: _to_numpy(definition.penalty_fn(features)).astype(np.float64)
                for name, definition in self._constraints.definitions.items()
            }


def _deriving_value(definition, features):
    """The value of `deriving_fn` as a float64 array."""
    return np.asarray(_to_numpy(definition.deriving_fn(features)), dtype=np.float64)


def _write_categorical(block, admissible, mode, margin, scale):
    """
    Move each row of a de-standardized categorical block to an admissible category: `"hard"` to the
    one-hot of the best-scoring one, `"margin"` to the one cheapest to raise past the row's maximum in
    the optimization variable's units.

    :param block: (torch.tensor) The de-standardized block of shape (batch_size, n_categories).
    :param admissible: (torch.tensor) The mask of the categories each row may take, of the same shape.
    :param mode: (str) `"hard"` or `"margin"`.
    :param margin: (float) By how much the chosen category exceeds the row's previous maximum.
    :param scale: (torch.tensor) The per-category standard deviation, of shape (n_categories,).
    """
    if mode == "hard":
        chosen = block.masked_fill(admissible <= 0, float("-inf")).argmax(dim=-1)
        return one_hot(chosen, block.shape[-1]).to(block.dtype)

    current = block.argmax(dim=-1)
    row_max = block.max(dim=-1, keepdim=True).values
    cost = ((row_max + margin - block).clamp(min=0) / scale).scatter(
        -1, current.unsqueeze(-1), 0.0
    )
    chosen = cost.masked_fill(admissible <= 0, float("inf")).argmin(dim=-1)

    moved = torch.nonzero(chosen != current).squeeze(-1)
    written = block.clone()
    written[moved, chosen[moved]] = row_max[moved, 0] + margin
    return written
