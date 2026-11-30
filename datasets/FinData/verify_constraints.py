#!/usr/bin/env python3
"""Consistency checks for the FinData constraint definitions and their plumbing.

Run from the repository root:

    python datasets/FinData/verify_constraints.py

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
import pandas as pd
import torch
from torch import nn

from attacks.fed_avg_inversion_attack import fed_avg_attack
from datasets.constraint import ConstraintManager
from datasets.constraint_dataset import ConstraintDataset
from datasets.fin_data import FinData
from models.fully_connected import FullyConnected

BATCH_SIZE = 32
LOCAL_LR = 0.05
ATTACK_ITERATIONS = 2000

DATA_DIR = Path(__file__).resolve().parent

# The first row of fin_data.csv, which is feasible.
CONSISTENT_ROW = {
    "A": 44.0,
    "H": 4.0,
    "S": 21590.0,
    "I_supp": 559.0,
    "I_total": 22149.0,
    "D": 109.0,
}

# One violating row per constraint, as overrides on the consistent row; some break a second one too.
VIOLATIONS = {
    "is older than 18": {"A": 10.0},
    "history_non_negative": {"H": -5.0},
    "salary_non_negative": {"S": -5.0},
    "i_supp_non_negative": {"I_supp": -5.0},
    "i_total_non_negative": {"I_total": -5.0},
    "d_non_negative": {"D": -5.0},
    "possible_history": {"H": 40.0},
    "income_is_sum": {"I_total": 99999.0},
}

VIOLATION_THRESHOLD = 0.5

RHO_INIT_PROBE = 0.37

# The feature blocks each constraint's residual must pass gradient to.
EXPECTED_GRADIENT_BLOCKS = {
    "is older than 18": {"A"},
    "history_non_negative": {"H"},
    "salary_non_negative": {"S"},
    "i_supp_non_negative": {"I_supp"},
    "i_total_non_negative": {"I_total"},
    "d_non_negative": {"D"},
    "possible_history": {"A", "H"},
    "income_is_sum": {"I_total", "I_supp", "S"},
}

# Score is the latent score behind the labels and y the label; neither is a model input.
NON_FEATURE_COLUMNS = ("Score", "y")


def encode_row(dataset, **overrides):
    """Build one raw encoded FinData row from named feature values."""
    row = torch.zeros(dataset.num_features)
    for name, value in {**CONSISTENT_ROW, **overrides}.items():
        _, indices = dataset.train_feature_index_map[name]
        row[indices[0]] = value
    return row


def fixture_batch(dataset, name):
    """A three-row batch that is feasible, violating, feasible."""
    return torch.stack(
        [
            encode_row(dataset),
            encode_row(dataset, **VIOLATIONS[name]),
            encode_row(dataset),
        ]
    )


def is_violated(residual, kind):
    return (
        residual.abs() > VIOLATION_THRESHOLD
        if kind == "eq"
        else residual > VIOLATION_THRESHOLD
    )


def check_schema(dataset, failures):
    """The declared feature schema matches the columns of `fin_data.csv`."""
    columns = pd.read_csv(DATA_DIR / "fin_data.csv", delimiter=",", decimal=".", nrows=0)
    dropped = set(columns) - set(dataset.features)
    if dropped != {"Score"}:
        failures.append(
            f"the schema drops {sorted(dropped)} from fin_data.csv, expected only ['Score'], the "
            "latent score the labels are thresholded from"
        )
    else:
        print(f"OK  the {len(dataset.features)} declared features are fin_data.csv's columns without Score")

    leaked = [name for name in NON_FEATURE_COLUMNS if name in dataset.train_features]
    if leaked:
        failures.append(
            f"{leaked} appear in train_features; Score is the latent score the labels are "
            "thresholded from and y is the label, so attacking either would not reconstruct a "
            "model input"
        )
    else:
        print(f"OK  {list(NON_FEATURE_COLUMNS)} excluded from the {len(dataset.train_features)} train features")

    # the constraints read every feature as a scalar column
    non_scalar = {
        name: indices
        for name, (kind, indices) in dataset.train_feature_index_map.items()
        if kind != "cont" or len(indices) != 1
    }
    if non_scalar:
        failures.append(
            f"{non_scalar} is not a single continuous column; the constraint definitions index "
            "every feature as a scalar"
        )
    else:
        print(f"OK  all {len(dataset.train_features)} train features are scalar and continuous")


def check_fixtures_match_registry(dataset, failures):
    """Every fixture names a registered constraint, and every constraint has a fixture."""
    registered = set(dataset.constraint_definitions())
    for label, names in (
        ("VIOLATIONS", set(VIOLATIONS)),
        ("EXPECTED_GRADIENT_BLOCKS", set(EXPECTED_GRADIENT_BLOCKS)),
    ):
        for name in sorted(names - registered):
            failures.append(f"{label} names {name!r}, which is not a registered constraint")
        for name in sorted(registered - names):
            failures.append(f"constraint {name!r} is registered but has no {label} fixture")
    if not failures:
        print(f"OK  fixtures cover all {len(registered)} registered constraints")


def check_penalty_shape_and_logic(dataset, failures):
    """Per-row residual, correct rows flagged, and penalty/test agreement across representations."""
    definitions = dataset.constraint_definitions()
    for name in VIOLATIONS:
        definition = definitions[name]
        batch = fixture_batch(dataset, name)
        residual = definition.penalty_fn(dataset._encoded_feature_dict(batch))

        if not torch.is_tensor(residual) or residual.shape != (3,):
            failures.append(
                f"{name}: penalty is not per-row, got {getattr(residual, 'shape', type(residual))}. "
                "The augmented Lagrangian keeps one dual per sample."
            )
            continue

        flagged = is_violated(residual, definition.kind).tolist()
        if flagged != [False, True, False]:
            failures.append(
                f"{name}: penalty flags {flagged}, expected [F, T, F] (residual={residual.tolist()})"
            )
            continue

        reported = float(
            np.mean(
                definition.test_fn(
                    dataset._decoded_feature_dict(
                        dataset.decode_batch(batch, standardized=False)
                    )
                )
            )
        )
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
    for name, expected in EXPECTED_GRADIENT_BLOCKS.items():
        batch = fixture_batch(dataset, name).requires_grad_(True)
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
                "a non-differentiable operation is severing the graph"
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
        worst = float(
            is_violated(definition.penalty_fn(encoded), definition.kind).float().max()
        )
        if reported != 0.0 or worst != 0.0:
            failures.append(
                f"{name}: ground truth violates it (test_fn={reported}, encoded rows flagged={worst}). "
                "A constraint the real data breaks pulls the reconstruction away from the truth."
            )
        else:
            print(f"OK  ground truth feasible ({X.shape[0]} rows)   {name}")


def check_standardized_round_trip(failures):
    """Standardizing and decoding gives back the raw data exactly."""
    dataset = FinData(device="cpu")
    raw = dataset.decode_batch(dataset.get_Xtrain(), standardized=False)
    dataset.standardize()
    round_trip = dataset.decode_batch(dataset.get_Xtrain(), standardized=True)
    changed = int((round_trip != raw).any(axis=1).sum())
    if changed:
        failures.append(
            f"{changed}/{len(raw)} rows change on a standardize/decode round trip; the statistics "
            "do not invert, so decoded ground truth leaves the integers its constraints are exact on"
        )
    else:
        print(f"OK  standardize/decode round trip reproduces all {len(raw)} rows exactly")


def check_rho_init(dataset, failures):
    """`rho_init` reaches every constraint state, scales the penalty, and survives a reset."""
    defaults = {
        "FinData": inspect.signature(FinData).parameters["rho_init"].default,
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

    probed = FinData(device="cpu", rho_init=RHO_INIT_PROBE)
    states = probed._constraints.states
    ignored = sorted(name for name, state in states.items() if state.rho != RHO_INIT_PROBE)
    if ignored:
        failures.append(
            f"FinData(rho_init={RHO_INIT_PROBE}) left {len(ignored)}/{len(states)} constraints at a "
            f"different rho ({ignored}); the argument is accepted but not plumbed through"
        )
    else:
        print(f"OK  rho_init reaches all {len(states)} constraint states")

    # at lambda = 0 the penalty is linear in rho
    batch = torch.stack(
        [encode_row(dataset, **overrides) for overrides in VIOLATIONS.values()]
    )
    single = float(probed.calculate_augmented_loss(batch))
    doubled = float(
        FinData(device="cpu", rho_init=2 * RHO_INIT_PROBE).calculate_augmented_loss(batch)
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

    probed.calculate_augmented_loss(batch)
    probed.update_dual_variables(batch)
    grown = sorted(name for name, state in states.items() if state.rho > RHO_INIT_PROBE)
    if not grown:
        failures.append(
            "no constraint's rho grew on a dual step over a batch that violates all of them, so "
            "the reset check below proves nothing"
        )
    probed.reset_constraints()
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


def check_driver_passes_rho_init(failures):
    """The experiment driver forwards `config.rho_init` into the dataset."""
    try:
        from coninv_experiments.custom_types import FinDataExperimentConfig
        from coninv_experiments.run_fin_data_inversion_attacks import build_dataset
    except ImportError as error:
        failures.append(f"cannot import the FinData driver to check rho_init plumbing: {error}")
        return

    if "rho_init" not in FinDataExperimentConfig._fields:
        failures.append("FinDataExperimentConfig has no rho_init field, so no run can set it")
        return

    config = FinDataExperimentConfig(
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
            FinData(device="cpu", **kwargs)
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
                f"FinData({kwargs}) was accepted; the constraint schedule would start from an "
                "invalid penalty parameter"
            )

    stream = io.StringIO()
    try:
        with contextlib.redirect_stdout(stream):
            FinData(device="cpu", rho_init=10.0, rho_max=10.0)
    except ValueError as error:
        failures.append(
            f"rho_init=rho_max raised {error!r} instead of warning; it is a degenerate but legal "
            "configuration, and the branch written for it is unreachable"
        )
    else:
        if "never increase" not in stream.getvalue():
            failures.append(
                "rho_init=rho_max constructed without a warning; the schedule is inert and "
                "nothing says so"
            )
        else:
            print("OK  rho_init=rho_max warns and constructs")


def check_attack_runs(failures):
    """The constrained attack completes with a finite loss; reports the constraints whose rho saturated."""
    torch.manual_seed(42)
    np.random.seed(42)
    dataset = FinData(device="cpu")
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
        failures.append(f"attack loss is not finite ({loss[0]})")
        return

    summary = dataset.constraint_summary()
    saturated = [name for name, state in summary.items() if state["rho"] >= 1e4]
    worst = max(summary.items(), key=lambda item: item[1]["violation"])
    print(
        f"OK  {ATTACK_ITERATIONS}-iteration constrained attack ran, loss={float(loss[0]):.4f}; "
        f"rho saturated for {len(saturated)}/{len(summary)} constraints; "
        f"worst violation {worst[0]!r}={worst[1]['violation']:.4g}"
    )
    if saturated:
        print(f"    saturated: {saturated}")


def main():
    failures = []
    dataset = FinData(device="cpu")
    print(
        f"{len(dataset.constraint_definitions())} constraints registered, "
        f"{len(dataset.get_Xtrain())} train rows\n"
    )

    check_schema(dataset, failures)
    print()
    check_fixtures_match_registry(dataset, failures)
    print()
    check_penalty_shape_and_logic(dataset, failures)
    print()
    check_gradients(dataset, failures)
    print()
    check_ground_truth_is_feasible(dataset, failures)
    print()
    check_standardized_round_trip(failures)
    print()
    check_rho_init(dataset, failures)
    print()
    check_rho_bounds_validation(failures)

    print("\n--- end-to-end ---")
    check_attack_runs(failures)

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
