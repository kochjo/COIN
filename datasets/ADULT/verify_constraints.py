#!/usr/bin/env python3
"""Consistency checks for the ADULT constraint definitions and their plumbing.

Run from the repository root:

    python datasets/ADULT/verify_constraints.py

Exits non-zero if any check fails.
"""

import contextlib
import copy
import inspect
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np
import torch
from torch import nn

from attacks.fed_avg_inversion_attack import fed_avg_attack
from datasets import ADULT
from datasets.constraint import ConstraintManager
from datasets.constraint_dataset import ConstraintDataset
from models.fully_connected import FullyConnected

# `datasets.ADULT` resolves to the class, not the subpackage.
constraints = sys.modules["datasets.ADULT.dataset_constraints"]

BATCH_SIZE = 32
LOCAL_LR = 0.05
ATTACK_ITERATIONS = 2000

# Unlike any default, so a state carrying it got it from the caller.
RHO_INIT_PROBE = 0.37

# One violating row per constraint, expressed as overrides on a consistent base row.
VIOLATIONS = {
    "education and education-num are consistent": {"education": "Doctorate", "education-num": 4},
    "married <-!-> unmarried": {"relationship": "Unmarried", "marital-status": "Married-civ-spouse"},
    "wife <-!-> unmarried": {"relationship": "Wife", "marital-status": "Divorced"},
    "husband <-!-> unmarried": {"relationship": "Husband", "marital-status": "Widowed"},
    "is older than 17": {"age": 10},
    "is younger than 90": {"age": 120},
    "capital gain is non-negative": {"capital-gain": -5},
    "capital gain is not too large": {"capital-gain": 200000},
    "capital loss is non-negative": {"capital-loss": -5},
    "capital loss is not too large": {"capital-loss": 9000},
    "hours per week lower bound": {"hours-per-week": -5},
    "hours per week upper bound": {"hours-per-week": 200},
    "education num lower bound": {"education-num": 0},
    "education num upper bound": {"education-num": 40},
}

CATEGORY_VECTORS = {
    ("relationship", "Unmarried"): "UNMARRIED_VECTOR",
    ("relationship", "Husband"): "HUSBAND_VECTOR",
    ("relationship", "Wife"): "WIFE_VECTOR",
    ("marital-status", "Married-AF-spouse"): "MARRIED_AF_SPOUSE_VECTOR",
    ("marital-status", "Married-spouse-absent"): "MARRIED_SPOUSE_ABSENT_VECTOR",
    ("marital-status", "Widowed"): "WIDOWED_VECTOR",
    ("marital-status", "Separated"): "SEPARATED_VECTOR",
    ("marital-status", "Never-married"): "NEVER_MARRIED_VECTOR",
    ("marital-status", "Divorced"): "DIVORCED_VECTOR",
    ("marital-status", "Married-civ-spouse"): "MARRIED_CIV_SPOUSE_VECTOR",
    ("occupation", "Armed-Forces"): "ARMED_FORCES_VECTOR",
    ("workclass", "Federal-gov"): "FEDERAL_GOV_VECTOR",
}

# Constraints whose residual is an indicator over categories, exactly 0 on a consistent decoding.
INDICATOR_CONSTRAINTS = (
    "married <-!-> unmarried",
    "wife <-!-> unmarried",
    "husband <-!-> unmarried",
)

EDUCATION_BY_LEVEL = [
    "Preschool", "1st-4th", "5th-6th", "7th-8th", "9th", "10th", "11th", "12th",
    "HS-grad", "Some-college", "Assoc-voc", "Assoc-acdm", "Bachelors", "Masters",
    "Prof-school", "Doctorate",
]

CONSISTENT_ROW = {
    "age": 40, "fnlwgt": 100000, "education": "Bachelors", "education-num": 13,
    "marital-status": "Never-married", "occupation": "Sales", "workclass": "Private",
    "relationship": "Not-in-family", "race": "White", "sex": "Male", "capital-gain": 0,
    "capital-loss": 0, "hours-per-week": 40, "native-country": "United-States",
}


def encode_row(dataset, **overrides):
    """Build one raw encoded ADULT row from named feature values."""
    row = torch.zeros(dataset.num_features)
    for name, value in {**CONSISTENT_ROW, **overrides}.items():
        feature_type, indices = dataset.train_feature_index_map[name]
        if feature_type == "cont":
            row[indices[0]] = value
        else:
            row[indices[list(dataset.train_features[name]).index(value)]] = 1.0
    return row


def is_violated(residual, kind):
    return residual.abs() > 0.5 if kind == "eq" else residual > 0.5


def check_category_orders(dataset, failures):
    """The one-hot vectors and the education level order match `ADULT.features`."""
    for (feature, category), vector_name in CATEGORY_VECTORS.items():
        vector = getattr(constraints, vector_name)
        categories = list(dataset.train_features[feature])
        expected = categories.index(category)
        if len(vector) != len(categories) or int(vector.argmax()) != expected:
            failures.append(
                f"{vector_name} points at index {int(vector.argmax())} of {len(vector)}, "
                f"but {feature}/{category} is at {expected} of {len(categories)}"
            )
    if list(dataset.train_features["education"]) != EDUCATION_BY_LEVEL:
        failures.append(
            "ADULT.features['education'] is no longer ordered by level, which silently "
            "invalidates EDUCATION_LEVELS in the education/education-num constraint"
        )
    print(f"OK  {len(CATEGORY_VECTORS)} one-hot vectors and the education level order still line up")


def check_fixtures_match_registry(dataset, failures):
    """Every fixture names a registered constraint, and every constraint has a fixture."""
    registered = set(dataset.constraint_definitions())
    for label, names in (
        ("VIOLATIONS", set(VIOLATIONS)),
        ("INDICATOR_CONSTRAINTS", set(INDICATOR_CONSTRAINTS)),
    ):
        for name in sorted(names - registered):
            failures.append(f"{label} names {name!r}, which is not a registered constraint")
    for name in sorted(registered - set(VIOLATIONS)):
        failures.append(f"constraint {name!r} is registered but has no VIOLATIONS fixture")
    if not failures:
        print(f"OK  fixtures cover all {len(registered)} registered constraints")


def check_penalty_shape_and_logic(dataset, failures):
    """Per-row residual, correct rows flagged, and penalty/test agreement across representations."""
    definitions = dataset.constraint_definitions()
    for name, overrides in VIOLATIONS.items():
        definition = definitions[name]
        batch = torch.stack([encode_row(dataset), encode_row(dataset, **overrides), encode_row(dataset)])
        residual = definition.penalty_fn(dataset._encoded_feature_dict(batch))

        if not torch.is_tensor(residual) or residual.shape != (3,):
            failures.append(
                f"{name}: penalty is not per-row, got {getattr(residual, 'shape', type(residual))}. "
                "The augmented Lagrangian keeps one dual per sample."
            )
            continue

        flagged = is_violated(residual, definition.kind).tolist()
        if flagged != [False, True, False]:
            failures.append(f"{name}: penalty flags {flagged}, expected [F, T, F] (residual={residual.tolist()})")
            continue

        reported = float(np.mean(definition.test_fn(dataset._decoded_feature_dict(dataset.decode_batch(batch, standardized=False)))))
        if not np.isclose(reported, 1 / 3):
            failures.append(
                f"{name}: test_fn reports {reported:.4f} on a batch where penalty_fn flags 1/3 of "
                "rows; the two representations disagree"
            )
            continue
        print(f"OK  per-row, correct rows, penalty/test agree   {name}")


def check_gradients(dataset, failures):
    """Every feature block a constraint mentions must receive gradient."""
    definitions = dataset.constraint_definitions()
    expected_blocks = {
        "education and education-num are consistent": {"education", "education-num"},
        "married <-!-> unmarried": {"relationship", "marital-status"},
        "wife <-!-> unmarried": {"relationship", "marital-status"},
        "husband <-!-> unmarried": {"relationship", "marital-status"},
    }
    for name, expected in expected_blocks.items():
        batch = torch.stack(
            [encode_row(dataset), encode_row(dataset, **VIOLATIONS[name]), encode_row(dataset)]
        ).requires_grad_(True)
        residual = definitions[name].penalty_fn(dataset._encoded_feature_dict(batch))
        grad = torch.autograd.grad(residual.sum(), batch, allow_unused=True)[0]
        if grad is None:
            failures.append(f"{name}: no gradient at all")
            continue
        touched = {
            feature
            for feature, (_, indices) in dataset.train_feature_index_map.items()
            if grad[:, indices].abs().sum() > 0
        }
        if not expected <= touched:
            failures.append(
                f"{name}: gradient reaches {sorted(touched)} but not {sorted(expected - touched)}; "
                "a non-differentiable operation (argmax, comparison) is severing the graph"
            )
            continue
        print(f"OK  gradient reaches {sorted(touched)}  <- {name}")


def check_ground_truth_is_feasible(dataset, failures):
    """Real data must satisfy every constraint, over the whole split rather than one batch."""
    X = dataset.get_Xtrain()
    decoded = dataset._decoded_feature_dict(dataset.decode_batch(X, standardized=False))
    encoded = dataset._encoded_feature_dict(X)
    for name, definition in dataset.constraint_definitions().items():
        reported = float(np.mean(definition.test_fn(decoded)))
        worst = float(is_violated(definition.penalty_fn(encoded), definition.kind).float().max())
        if reported != 0.0 or worst != 0.0:
            failures.append(
                f"{name}: ground truth violates it (test_fn={reported}, encoded rows flagged={worst}). "
                "A constraint the real data breaks pulls the reconstruction away from the truth."
            )
        else:
            print(f"OK  ground truth feasible ({X.shape[0]} rows)   {name}")


def check_rho_init(failures):
    """`rho_init` reaches every constraint state, scales the penalty, and survives a reset."""
    defaults = {
        "ADULT": inspect.signature(ADULT).parameters["rho_init"].default,
        "_register_constraints": inspect.signature(
            ConstraintDataset._register_constraints
        ).parameters["rho_init"].default,
        "ConstraintManager.add": inspect.signature(ConstraintManager.add)
        .parameters["rho_init"].default,
    }
    if len(set(defaults.values())) != 1:
        failures.append(
            f"the rho_init defaults disagree across the chain: {defaults}. Which starting penalty "
            "a caller gets would depend on the layer it entered through."
        )
    else:
        print(f"OK  rho_init defaults to {next(iter(defaults.values()))} at every layer")

    dataset = ADULT(device="cpu", rho_init=RHO_INIT_PROBE)
    states = dataset._constraints.states
    ignored = sorted(name for name, state in states.items() if state.rho != RHO_INIT_PROBE)
    if ignored:
        failures.append(
            f"ADULT(rho_init={RHO_INIT_PROBE}) left {len(ignored)}/{len(states)} constraints at a "
            f"different rho ({ignored}); the argument is accepted but not plumbed through"
        )
    else:
        print(f"OK  rho_init reaches all {len(states)} constraint states")

    # at lambda = 0 the penalty is linear in rho
    batch = torch.stack([encode_row(dataset, **overrides) for overrides in VIOLATIONS.values()])
    single = float(dataset.calculate_augmented_loss(batch))
    doubled = float(
        ADULT(device="cpu", rho_init=2 * RHO_INIT_PROBE).calculate_augmented_loss(batch)
    )
    if single <= 0:
        failures.append(
            f"the violating fixture batch produces no penalty ({single}); the rho_init scaling "
            "check cannot say anything"
        )
    elif not np.isclose(doubled, 2 * single, rtol=1e-5):
        failures.append(
            f"doubling rho_init moved the penalty {single:.6g} -> {doubled:.6g}, expected "
            f"{2 * single:.6g}; rho_init is stored but does not scale the penalty"
        )
    else:
        print(f"OK  penalty scales with rho_init ({single:.4g} -> {doubled:.4g} when doubled)")

    dataset.calculate_augmented_loss(batch)
    dataset.update_dual_variables(batch)
    grown = sorted(name for name, state in states.items() if state.rho > RHO_INIT_PROBE)
    if not grown:
        failures.append(
            "no constraint's rho grew on a dual step over a batch that violates all of them, so "
            "the reset check below proves nothing"
        )
    dataset.reset_constraints()
    stale = sorted(name for name, state in states.items() if state.rho != RHO_INIT_PROBE)
    if stale:
        failures.append(
            f"after reset_constraints() {len(stale)} constraints did not return to "
            f"rho_init={RHO_INIT_PROBE} ({stale}); ConstraintState.rho0 is not tracking rho_init"
        )
    else:
        print(f"OK  reset_constraints() restores rho_init for all {len(states)} constraints "
              f"(grew for {len(grown)} on the dual step)")

    check_driver_passes_rho_init(failures)


def check_rho_bounds_validation(failures):
    """Invalid (rho_init, rho_max) pairs raise with their own message; a degenerate pair warns."""
    rejected = {
        "rho_init=0": (dict(rho_init=0.0), "rho_init must be positive"),
        "rho_init<0": (dict(rho_init=-0.5), "rho_init must be positive"),
        "rho_init>rho_max": (dict(rho_init=50.0, rho_max=10.0), "exceeds rho_max"),
        "rho_max<0": (dict(rho_max=-1.0), "rho_max must be positive"),
        "rho_max=0": (dict(rho_max=0.0), "rho_max must be positive"),
    }
    for label, (kwargs, expected) in rejected.items():
        try:
            ADULT(device="cpu", **kwargs)
        except ValueError as error:
            if expected not in str(error):
                failures.append(
                    f"{label} raises {str(error)!r}, which does not mention {expected!r}; the "
                    "branch meant for this case is shadowed by an earlier one"
                )
            else:
                print(f"OK  {label} rejected: {error}")
        else:
            failures.append(
                f"ADULT({kwargs}) was accepted; the constraint schedule would start from an "
                "invalid penalty parameter"
            )

    warned = {
        "rho_init=rho_max": (dict(rho_init=10.0, rho_max=10.0), "never increase"),
    }
    for label, (kwargs, expected) in warned.items():
        stream = io.StringIO()
        try:
            with contextlib.redirect_stdout(stream):
                ADULT(device="cpu", **kwargs)
        except ValueError as error:
            failures.append(
                f"{label} raised {error!r} instead of warning; it is a degenerate but legal "
                "configuration, and the branch written for it is unreachable"
            )
            continue
        if expected not in stream.getvalue():
            failures.append(
                f"{label} constructed without a warning mentioning {expected!r}; the schedule is "
                "inert and nothing says so"
            )
        else:
            print(f"OK  {label} warns and constructs")

    stream = io.StringIO()
    with contextlib.redirect_stdout(stream):
        ADULT(device="cpu", rho_init=RHO_INIT_PROBE, rho_max=1e4)
    if "Warning" in stream.getvalue():
        failures.append(
            f"a valid (rho_init={RHO_INIT_PROBE}, rho_max=1e4) pair warns: "
            f"{stream.getvalue().strip()!r}"
        )
    else:
        print("OK  a valid rho_init/rho_max pair constructs silently")


def check_driver_passes_rho_init(failures):
    """The experiment driver forwards `config.rho_init` into the dataset."""
    try:
        from coninv_experiments.custom_types import AdultExperimentConfig
        from coninv_experiments.run_adult_inversion_attacks import build_dataset
    except ImportError as error:
        failures.append(f"cannot import the ADULT driver to check rho_init plumbing: {error}")
        return

    if "rho_init" not in AdultExperimentConfig._fields:
        failures.append("AdultExperimentConfig has no rho_init field, so no run can set it")
        return

    config = AdultExperimentConfig(
        iterations_list=[10],
        device="cpu",
        random_seed=42,
        override=True,
        max_n_cpus=1,
        n_samples=1,
        batch_size=BATCH_SIZE,
        rho_init=RHO_INIT_PROBE,
    )
    states = build_dataset(config)._constraints.states
    ignored = sorted(name for name, state in states.items() if state.rho != RHO_INIT_PROBE)
    if ignored:
        failures.append(
            f"build_dataset ignored config.rho_init for {len(ignored)}/{len(states)} constraints "
            f"({ignored}); the config field is dead"
        )
    else:
        print(f"OK  build_dataset forwards config.rho_init to all {len(states)} constraints")


def check_attack_runs(failures, projection):
    """The constrained attack completes; returns the constraints whose rho saturated."""
    torch.manual_seed(42)
    np.random.seed(42)
    dataset = ADULT(device="cpu", categorical_projection=projection)
    dataset.standardize()

    net = FullyConnected(dataset.num_features, [100, 100, 2])
    indices = np.random.randint(len(dataset.get_Xtrain()), size=BATCH_SIZE)
    X, y = dataset.get_Xtrain()[indices], dataset.get_ytrain()[indices]

    criterion = nn.CrossEntropyLoss()
    gradient = torch.autograd.grad(criterion(net(X), y), list(net.parameters()))
    after = copy.deepcopy(net)
    with torch.no_grad():
        for parameter, grad in zip(after.parameters(), gradient):
            parameter -= LOCAL_LR * grad

    _, loss = fed_avg_attack(
        original_net=net,
        attacked_clients_params=[[p.detach().clone() for p in after.parameters()]],
        n_local_epochs=1,
        local_batch_size=BATCH_SIZE,
        lr=LOCAL_LR,
        dataset=dataset,
        per_client_ground_truth_data=[X],
        per_client_ground_truth_labels=[y],
        attack_iterations=ATTACK_ITERATIONS,
        attack_learning_rate=0.06,
        reconstruction_loss="cosine_sim",
        initialization_mode="uniform",
        softmax_trick=True,
        temperature_mode="constant",
        sigmoid_trick=True,
        sign_trick=True,
        device="cpu",
        criterion=criterion,
        use_constraints=True,
    )

    if not np.isfinite(float(loss[0])):
        failures.append(f"[{projection}] attack loss is not finite ({loss[0]})")
        return

    summary = dataset.constraint_summary()
    saturated = [name for name, state in summary.items() if state["rho"] >= 1e4]
    worst = max(summary.items(), key=lambda item: item[1]["violation"])
    print(
        f"OK  [{projection}] {ATTACK_ITERATIONS}-iteration constrained attack ran, "
        f"loss={float(loss[0]):.4f}; rho saturated for {len(saturated)}/{len(summary)} constraints; "
        f"worst violation {worst[0]!r}={worst[1]['violation']:.4g}"
    )
    if saturated:
        print(f"    saturated: {saturated}")
    return saturated


def main():
    failures = []
    dataset = ADULT(device="cpu")
    print(f"{len(dataset.constraint_definitions())} constraints registered, "
          f"projection={dataset.categorical_projection!r}\n")

    check_fixtures_match_registry(dataset, failures)
    print()
    check_category_orders(dataset, failures)
    print()
    check_penalty_shape_and_logic(dataset, failures)
    print()
    check_gradients(dataset, failures)
    print()
    check_ground_truth_is_feasible(dataset, failures)
    print()
    check_rho_init(failures)
    print()
    check_rho_bounds_validation(failures)

    print("\n--- end-to-end, both projections ---")
    saturated = {p: check_attack_runs(failures, p) for p in ("ste", "softmax")}
    floored = [name for name in saturated.get("ste") or () if name in INDICATOR_CONSTRAINTS]
    if floored:
        failures.append(
            f"the default 'ste' projection saturated rho for indicator constraints {floored}; "
            "those reach exactly 0 on any consistent decoding, so a pinned rho means the projection "
            "is penalizing rows that are not actually violated"
        )

    print()
    if failures:
        print("FAILURES:")
        for failure in failures:
            print(f"  - {failure}")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
