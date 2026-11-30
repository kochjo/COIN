#!/usr/bin/env python3
"""Consistency checks for the LCLD constraint definitions and their plumbing.

Run from the repository root:

    python datasets/LCLD/verify_constraints.py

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
from datasets import LCLD
from datasets.constraint import ConstraintManager
from datasets.constraint_dataset import ConstraintDataset
from datasets.lcld import INTEGER_FEATURES
from models.fully_connected import FullyConnected

BATCH_SIZE = 32
LOCAL_LR = 0.05
ATTACK_ITERATIONS = 2000

MAX_SAMPLES = 200000

# The rho checks need no more rows.
RHO_MAX_SAMPLES = 5000

# Unlike any default, so a state carrying it got it from the caller.
RHO_INIT_PROBE = 0.37

DATA_DIR = Path(__file__).resolve().parent

# A real feasible row, with `pub_rec >= 1` for `SafeDivision`'s quotient branch.
CONSISTENT_ROW = {
    "loan_amnt": 1825.0,
    "term": 36.0,
    "int_rate": 8.9,
    "installment": 57.95,
    "sub_grade": 4.0,
    "emp_length": 0.0,
    "home_ownership": "1",
    "annual_inc": 37260.0,
    "verification_status": "1",
    "purpose": "0",
    "dti": 20.55,
    "open_acc": 7.0,
    "pub_rec": 1.0,
    "revol_bal": 1844.0,
    "revol_util": 36.9,
    "total_acc": 41.0,
    "initial_list_status": "1",
    "application_type": "0",
    "mort_acc": 0.0,
    "pub_rec_bankruptcies": 1.0,
    "fico_score": 702.0,
    "month_of_year": 3.0,
    "ratio_loan_amnt_annual_inc": 0.0489801395598497,
    "ratio_open_acc_total_acc": 0.1707317073170731,
    "month_since_earliest_cr_line": 195.0,
    "ratio_pub_rec_month_since_earliest_cr_line": 0.0051282051282051,
    "ratio_pub_rec_bankruptcies_month_since_earliest_cr_line": 0.0051282051282051,
    "ratio_pub_rec_bankruptcies_pub_rec": 1.0,
}

# One violating row per constraint, as overrides on the consistent row.
VIOLATIONS = {
    "installment matches the amortization formula": {"installment": 500.0},
    "open accounts do not exceed total accounts": {"open_acc": 60.0},
    "bankruptcies do not exceed public records": {"pub_rec_bankruptcies": 5.0},
    "term is 36 or 60 months": {"term": 48.0},
    "loan amount over annual income ratio is consistent": {"ratio_loan_amnt_annual_inc": 0.9},
    "open over total accounts ratio is consistent": {"ratio_open_acc_total_acc": 0.5},
    "public records over credit history ratio is consistent": {"ratio_pub_rec_month_since_earliest_cr_line": 0.2},
    "bankruptcies over credit history ratio is consistent": {"ratio_pub_rec_bankruptcies_month_since_earliest_cr_line": 0.2},
    "bankruptcies over public records ratio is consistent": {"ratio_pub_rec_bankruptcies_pub_rec": -0.5},
}

VIOLATION_THRESHOLD = 0.5

# The feature blocks each constraint's residual must pass gradient to.
EXPECTED_GRADIENT_BLOCKS = {
    "installment matches the amortization formula": {"installment", "loan_amnt", "int_rate", "term"},
    "open accounts do not exceed total accounts": {"open_acc", "total_acc"},
    "bankruptcies do not exceed public records": {"pub_rec_bankruptcies", "pub_rec"},
    "term is 36 or 60 months": {"term"},
    "loan amount over annual income ratio is consistent": {"ratio_loan_amnt_annual_inc", "loan_amnt", "annual_inc"},
    "open over total accounts ratio is consistent": {"ratio_open_acc_total_acc", "open_acc", "total_acc"},
    "public records over credit history ratio is consistent": {"ratio_pub_rec_month_since_earliest_cr_line", "pub_rec", "month_since_earliest_cr_line"},
    "bankruptcies over credit history ratio is consistent": {"ratio_pub_rec_bankruptcies_month_since_earliest_cr_line", "pub_rec_bankruptcies", "month_since_earliest_cr_line"},
    "bankruptcies over public records ratio is consistent": {"ratio_pub_rec_bankruptcies_pub_rec", "pub_rec", "pub_rec_bankruptcies"},
}

# The fraction of real rows a constraint may break; 0.046% of the rows break the amortization formula.
GROUND_TRUTH_TOLERANCE = {
    "installment matches the amortization formula": 1e-3,
}


def encode_row(dataset, **overrides):
    """Build one raw encoded LCLD row from named feature values."""
    row = torch.zeros(dataset.num_features)
    for name, value in {**CONSISTENT_ROW, **overrides}.items():
        feature_type, indices = dataset.train_feature_index_map[name]
        if feature_type == "cont":
            row[indices[0]] = value
        else:
            row[indices[list(dataset.train_features[name]).index(value)]] = 1.0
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
    """The declared feature schema matches `lcld_v2_metadata.csv`."""
    metadata = pd.read_csv(DATA_DIR / "lcld_v2_metadata.csv").set_index("feature")

    declared = set(dataset.features)
    documented = set(metadata.index)
    dropped = documented - declared
    if dropped != {"issue_d"}:
        failures.append(
            f"the schema drops {sorted(dropped)} relative to the metadata, expected only "
            "['issue_d'] (superseded by month_of_year and month_since_earliest_cr_line in v2)"
        )
    for name in sorted(declared - documented):
        failures.append(f"feature {name!r} is declared but not described in the metadata")

    for name, categories in dataset.features.items():
        if name not in documented:
            continue
        row = metadata.loc[name]
        if categories is None:
            if row["type"] == "cat":
                failures.append(f"{name!r} is typed 'cat' in the metadata but declared continuous")
            continue
        if row["type"] != "cat":
            failures.append(f"{name!r} is typed {row['type']!r} in the metadata but declared categorical")
        expected = int(float(row["max"])) - int(float(row["min"])) + 1
        if len(categories) != expected:
            failures.append(
                f"{name!r} declares {len(categories)} categories but the metadata's code range "
                f"[{row['min']}, {row['max']}] holds {expected}"
            )

    integer_typed = {
        name
        for name in declared & documented
        if metadata.loc[name, "type"] == "int" and dataset.features[name] is None
    }
    if set(INTEGER_FEATURES) != integer_typed:
        failures.append(
            f"INTEGER_FEATURES is {sorted(INTEGER_FEATURES)} but the metadata types "
            f"{sorted(integer_typed)} as integer-valued continuous features; decode_batch would "
            "round the wrong columns"
        )

    if list(dataset.features)[-1] != dataset.label:
        failures.append(
            f"the label {dataset.label!r} is not the last declared feature, so the "
            "features/labels split by column position is wrong"
        )

    if not failures:
        print(f"OK  schema agrees with lcld_v2_metadata.csv on all {len(documented)} columns")


def check_fixtures_match_registry(dataset, failures):
    """Every fixture names a registered constraint, and every constraint has a fixture."""
    registered = set(dataset.constraint_definitions())
    for label, names in (
        ("VIOLATIONS", set(VIOLATIONS)),
        ("EXPECTED_GRADIENT_BLOCKS", set(EXPECTED_GRADIENT_BLOCKS)),
        ("GROUND_TRUTH_TOLERANCE", set(GROUND_TRUTH_TOLERANCE)),
    ):
        for name in sorted(names - registered):
            failures.append(f"{label} names {name!r}, which is not a registered constraint")
    for name in sorted(registered - set(VIOLATIONS)):
        failures.append(f"constraint {name!r} is registered but has no VIOLATIONS fixture")
    for name in sorted(registered - set(EXPECTED_GRADIENT_BLOCKS)):
        failures.append(f"constraint {name!r} is registered but has no gradient fixture")
    if not failures:
        print(f"OK  fixtures cover all {len(registered)} registered constraints")


def check_penalty_shape_and_logic(dataset, failures):
    """Per-row residual, correct rows flagged, and penalty/test agreement across representations."""
    for name, definition in dataset.constraint_definitions().items():
        batch = fixture_batch(dataset, name)
        residual = definition.penalty_fn(dataset._encoded_feature_dict(batch))

        if not torch.is_tensor(residual) or residual.shape != (3,):
            failures.append(
                f"{name}: penalty is not per-row, got {getattr(residual, 'shape', type(residual))}. "
                "The augmented Lagrangian keeps one dual per sample."
            )
            continue
        if not torch.isfinite(residual).all():
            failures.append(f"{name}: penalty is not finite on the fixtures ({residual.tolist()})")
            continue

        flagged = is_violated(residual, definition.kind).tolist()
        if flagged != [False, True, False]:
            failures.append(
                f"{name}: penalty flags {flagged}, expected [F, T, F] (residual={residual.tolist()})"
            )
            continue

        decoded = dataset._decoded_feature_dict(dataset.decode_batch(batch, standardized=False))
        reported = float(np.mean(definition.test_fn(decoded)))
        if not np.isclose(reported, 1 / 3):
            failures.append(
                f"{name}: test_fn reports {reported:.4f} on a batch where penalty_fn flags 1/3 of "
                "rows; the two representations disagree"
            )
            continue
        print(f"OK  per-row, correct rows, penalty/test agree   {name}")


def check_gradients(dataset, failures):
    """Every feature block a constraint's residual depends on receives gradient."""
    for name, expected in EXPECTED_GRADIENT_BLOCKS.items():
        batch = fixture_batch(dataset, name).requires_grad_(True)
        residual = dataset.constraint_definitions()[name].penalty_fn(
            dataset._encoded_feature_dict(batch)
        )
        grad = torch.autograd.grad(residual.sum(), batch, allow_unused=True)[0]
        if grad is None:
            failures.append(f"{name}: no gradient at all")
            continue
        if not torch.isfinite(grad).all():
            failures.append(f"{name}: gradient is not finite")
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


def check_penalty_is_finite_off_distribution(dataset, failures):
    """The penalty and its gradient stay finite far outside the data, where the attack can go."""
    index = {name: indices[0] for name, (_, indices) in dataset.train_feature_index_map.items()}
    probes = {
        "term = 0": {"term": 0.0},
        "term far negative": {"term": -50.0},
        "int_rate = 0": {"int_rate": 0.0},
        "int_rate far negative": {"int_rate": -5000.0},
        "annual_inc = 0": {"annual_inc": 0.0},
        "total_acc = 0": {"total_acc": 0.0},
        "credit history = 0": {"month_since_earliest_cr_line": 0.0},
        "pub_rec at the SafeDivision branch": {"pub_rec": 0.5 - 1e-4},
        "every denominator at 0": {
            "term": 0.0,
            "int_rate": 0.0,
            "annual_inc": 0.0,
            "total_acc": 0.0,
            "month_since_earliest_cr_line": 0.0,
            "pub_rec": 0.0,
        },
    }

    torch.manual_seed(0)
    for label, overrides in probes.items():
        variables = (torch.rand(BATCH_SIZE, dataset.num_features) * 6 - 3) * dataset.std + dataset.mean
        for name, value in overrides.items():
            variables[:, index[name]] = value
        variables = variables.detach().requires_grad_(True)

        penalty = dataset.calculate_augmented_loss(variables)
        gradient = torch.autograd.grad(penalty, variables)[0]
        if not torch.isfinite(penalty) or not torch.isfinite(gradient).all():
            failures.append(
                f"penalty at '{label}' is not finite (loss={float(penalty)}, "
                f"finite gradient={bool(torch.isfinite(gradient).all())})"
            )
        else:
            print(f"OK  finite penalty and gradient   {label}")
    dataset.reset_constraints()


def check_ground_truth_is_feasible(dataset, failures):
    """Real data must satisfy every constraint, over the whole split rather than one batch."""
    X = dataset.get_Xtrain()
    decoded = dataset._decoded_feature_dict(dataset.decode_batch(X, standardized=False))
    encoded = dataset._encoded_feature_dict(X)
    for name, definition in dataset.constraint_definitions().items():
        tolerance = GROUND_TRUTH_TOLERANCE.get(name, 0.0)
        reported = float(np.mean(definition.test_fn(decoded)))
        flagged = float(is_violated(definition.penalty_fn(encoded), definition.kind).float().mean())
        if reported > tolerance or flagged > tolerance:
            failures.append(
                f"{name}: ground truth violates it beyond the allowed {tolerance:g} "
                f"(test_fn={reported:g}, encoded rows flagged={flagged:g}). "
                "A constraint the real data breaks pulls the reconstruction away from the truth."
            )
        else:
            suffix = f", within the allowed {tolerance:g}" if tolerance else ""
            print(f"OK  ground truth feasible ({X.shape[0]} rows, test_fn={reported:g}{suffix})   {name}")


def check_rho_init(failures):
    """`rho_init` reaches every constraint state, scales the penalty, and survives a reset."""
    defaults = {
        "LCLD": inspect.signature(LCLD).parameters["rho_init"].default,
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

    dataset = LCLD(device="cpu", max_samples=RHO_MAX_SAMPLES, rho_init=RHO_INIT_PROBE)
    states = dataset._constraints.states
    ignored = sorted(name for name, state in states.items() if state.rho != RHO_INIT_PROBE)
    if ignored:
        failures.append(
            f"LCLD(rho_init={RHO_INIT_PROBE}) left {len(ignored)}/{len(states)} constraints at a "
            f"different rho ({ignored}); the argument is accepted but not plumbed through"
        )
    else:
        print(f"OK  rho_init reaches all {len(states)} constraint states")

    # at lambda = 0 the penalty is linear in rho
    batch = torch.stack(
        [encode_row(dataset, **overrides) for overrides in VIOLATIONS.values()]
    )
    single = float(dataset.calculate_augmented_loss(batch))
    doubled = float(
        LCLD(
            device="cpu", max_samples=RHO_MAX_SAMPLES, rho_init=2 * RHO_INIT_PROBE
        ).calculate_augmented_loss(batch)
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


def check_driver_passes_rho_init(failures):
    """The experiment driver forwards `config.rho_init` into the dataset."""
    try:
        from coninv_experiments.custom_types import LcldExperimentConfig
        from coninv_experiments.run_lcld_inversion_attacks import build_dataset
    except ImportError as error:
        failures.append(f"cannot import the LCLD driver to check rho_init plumbing: {error}")
        return

    if "rho_init" not in LcldExperimentConfig._fields:
        failures.append("LcldExperimentConfig has no rho_init field, so no run can set it")
        return

    config = LcldExperimentConfig(
        iterations_list=[10],
        device="cpu",
        random_seed=42,
        override=True,
        max_n_cpus=1,
        n_samples=1,
        batch_size=BATCH_SIZE,
        rho_init=RHO_INIT_PROBE,
        max_samples=RHO_MAX_SAMPLES,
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
            LCLD(device="cpu", max_samples=RHO_MAX_SAMPLES, **kwargs)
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
                f"LCLD({kwargs}) was accepted; the constraint schedule would start from an "
                "invalid penalty parameter"
            )

    stream = io.StringIO()
    try:
        with contextlib.redirect_stdout(stream):
            LCLD(
                device="cpu", max_samples=RHO_MAX_SAMPLES, rho_init=10.0, rho_max=10.0
            )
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


def check_attack_runs(failures, projection):
    """The constrained attack completes with a finite loss; reports the constraints whose rho saturated."""
    torch.manual_seed(42)
    np.random.seed(42)
    dataset = LCLD(device="cpu", categorical_projection=projection, max_samples=MAX_SAMPLES)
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


def main():
    failures = []
    dataset = LCLD(device="cpu", max_samples=MAX_SAMPLES)
    print(
        f"{len(dataset.constraint_definitions())} constraints registered, "
        f"projection={dataset.categorical_projection!r}, "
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
    check_penalty_is_finite_off_distribution(dataset, failures)
    print()
    check_ground_truth_is_feasible(dataset, failures)
    print()
    check_rho_init(failures)
    print()
    check_rho_bounds_validation(failures)

    print("\n--- end-to-end, both projections ---")
    for projection in ("ste", "softmax"):
        check_attack_runs(failures, projection)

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
